# Multi-Directional 5×5 Sobel Edge Detection with AVX2

**Group 4**
- Copon, Matthew Joshua
- Lee, Ashley Fiona
- Ong, Eiress Bassey
- Xu, Kai Wen

## Abstract

The Sobel operator is one of the most popular edge detection operators, with applications in remote sensing, medical image processing and industrial detection [1]. It finds the approximate absolute gradient magnitude at each pixel. Standard implementations use a 3×3 kernel that considers only horizontal and vertical directions. Chang et al. [1] expanded the operator to a 5×5 size with four directional filters (0°, 90°, 45°, 135°), adding two diagonal directions. They state that the 5×5 operator is less affected by noise than the 3×3 operator and that four directions show more texture than two, which they compare visually in their Fig. 1. Their implementation targets NVIDIA GPUs using CUDA, which requires dedicated hardware.

This project implements the four-direction 5×5 Sobel operator in three versions: a direct scalar C version, an optimized scalar C version and an AVX2 version. The AVX2 version is written in x86-64 assembly using SIMD instructions.The optimized scalar and AVX2 versions use the separable form for the horizontal and vertical filters and the sum-difference transformation of [1] for the diagonal filters. The group aims to analyze the differences of SIMD-based performance benefits based in real world algorithms such as sobel edge detection. The group will compare the 3×3 two-direction, 5×5 two-direction and 5×5 four-direction operators in scalar C. The optimized scalar and AVX2 versions are each checked against the direct version gradient by gradient, before any absolute value or sum, and the direct version is checked against hand-worked values. Execution time and speedup are measured at 512×512, 1024×1024 and 2048×2048.

**Contents**

1. [Final Report](#final-report)
2. [Mid-Project Milestone (Week 10)](#part-2-mid-project-milestone-week-10)
3. [Proposal (Week 6)](#part-3-proposal-week-6)
4. [AI Usage](#ai-usage) and [References](#references)

---

## Final Report

[Final Report Presentation](https://drive.google.com/drive/folders/1Iiz6WbS_mbMnRbnDQIrrQrcuqdFF2XP0?usp=sharing)
#### Design methodology

1. **3×3 and 5×5 two-direction (C).** The baselines, written from the kernel weights.
2. **5×5 four-direction, direct (C).** Computes Gx, Gy, Gd and Gdt from their 25 weights exactly as printed in Chang et al. [1], with no transformations. Because it does not depend on our derivation, it is the reference every other version is checked against.
3. **5×5 four-direction, optimized (C).** Gx and Gy are computed as separable filters, the diagonals through the sum and difference filters S and D, and the result is combined as max(|S|, |D|). Each input row is filtered once into a ring of five row buffers and reused by five output rows.
4. **5×5 four-direction, AVX2.** The same algorithm as the optimized C version, 16 output pixels per step. Pixels are loaded 16 at a time and widened to 16 bits with `vpmovzxbw`. A horizontal pass turns each new input row into four rows of values (hx, hy, A and B) using only additions, subtractions and shifts (`vpaddw`, `vpsubw`, `vpsllw`), with no multiplications, and keeps them in a ring of five rows, so every input row is processed once and reused by five output rows. A vertical pass down the five input rows gives V0 and V1 for D. For each block of 16 pixels, Gx, Gy and S are combined from the ring and D from V0 and V1. The combine step takes `vpabsw` of each, `vpmaxsw` for max(|S|, |D|), adds them, shifts right by 4 (`vpsrlw`), clamps with `vpminuw`, narrows with `vpackuswb` and restores pixel order with `vpermq`. When the interior width (width − 4) is not a multiple of 16, the last block is moved left so it ends at the last interior pixel and overlaps the previous one; a scalar loop is used only for images narrower than 20 pixels.

#### Testing methodology

- **Exact comparison against the direct version.** Everything is integer arithmetic, so no tolerance is needed. `main.c` compares the optimized C and AVX2 output images with the direct output pixel by pixel, prints the number of differing pixels, the largest difference and the first mismatch if any pixel differs, and ends with `ALL OK` only if everything matches.
- **Gradients before clamping.** The final image can hide errors: with the ÷16 scaling and the clamp to 255, a sum of 5,000 and a sum of 40,000 both become 255, and sums of 50 and 63 both become 3. The raw gradients were therefore compared with the direct version before any absolute value, sum or clamp (see the mid-project checklist below).
- **Results.** On all 9 test images (512×512, 1024×1024, 2048×2048), every plane and every final pixel of the optimized and AVX2 versions match the direct version. `--selftest` passes the 8×8 hand-checked values (3×3 pixel (2,2) = 6; 5×5 two-direction pixel (3,3) = 30 / 8 = 3; 5×5 four-direction pixel (3,3): Gx = 15, Gy = 15, Gd = 20, Gdt = 0, S = 20, D = 20, sum = 50, G = 50 / 16 = 3) and all 21 awkward sizes. The 3×3, 5×5 two-direction (÷8) and 5×5 four-direction (÷16) outputs match OpenCV 4.7, with the same scaling, on every interior pixel of all 9 images.

#### "Aha" moments

1. **The diagonals collapse into two cheap filters.** For any two numbers, |a| + |b| = max(|a + b|, |a − b|). Applied to Gd and Gdt, this means |Gd| + |Gdt| = max(|S|, |D|), with S = Gd + Gdt and D = Gd − Gdt. Both S and D have an all-zero middle row or column and mirrored halves, so each needs only two distinct 1-D weight sets, and no halving step is required.
2. **A bright edge could have turned black.** The sum |Gx| + |Gy| + max(|S|, |D|) is at most 42,330, which fits in unsigned 16 bits but not in signed 16 bits (at most 32,767). `vpackuswb` reads its input as signed, so a value above 32,767 would be narrowed to 0 instead of 255. The fix is to shift, clamp with the unsigned minimum `vpminuw` and only then pack.
3. **`vpackuswb` works inside each 128-bit lane.** After packing, the 16 results are not in pixel order, so a `vpermq` is needed before the store.
4. **The output was mostly white.** Without scaling, many pixels of the 5×5 outputs were clamped to 255 and the images looked mostly white. Before the clamp, the 5×5 two-direction sum is divided by 8 (`>> 3`) and the 5×5 four-direction sum by 16 (`>> 4`); the 3×3 two-direction output is not scaled. The direct, optimized and AVX2 versions of the four-direction operator all use the same shift (`vpsrlw` in AVX2), so they still match exactly. The gradient check compares the sum before the shift and the clamp.
5. **Padded ring rows.** In the optimized version, each output pixel reads from 13 ring rows. The ring rows are placed `width + 32` elements apart instead of `width`, so that with a power-of-two width such as 2048 the rows are not exactly 4096 bytes apart. The row buffers for Gx, Gy, A, B, V0 and V1 are in one scratch block of `sobel5x5_scratch_size(width)` bytes that the caller passes to the optimized and AVX2 versions.
6. **The last block does not need a scalar loop.** The plan was to finish the last partial block of each row with the scalar loop. Instead, when the interior width is not a multiple of 16, the last vector block is moved left so it ends exactly at the last interior pixel (x = w − 3). It overlaps the previous block and recomputes a few pixels with the same values. A scalar loop (from the 25 weights) is used only when the row is narrower than one block (width under 20).
7. **The scalar version has to be kept scalar.** Without the pragma, the `/Qvec-report:2` report shows the compiler vectorizing two of the loops in `sobel5x5_4dir_opt.c` (the horizontal pass and the V0/V1 pass), which would make the "scalar" baseline partly SIMD. Every loop in `sobel5x5_4dir_opt.c` has `#pragma loop(no_vector)`, so the compiler does not vectorize them (the `/Qvec-report:2` report says "not vectorized due to reason '1400'" for each), and the SIMD speedup compares scalar loops with AVX2 code.
8. **Testing the gradients without changing the timed AVX2 code.** `sobel5x5_4dir_direct_grad`, `sobel5x5_4dir_opt_grad` and `sobel5x5_4dir_avx2_grad` write seven `int16` planes: Gx, Gy, S, D, Gd, Gdt and the sum before the clamp. The AVX2 test function is the same assembly emitted a second time from a NASM macro with the extra stores switched on (`%if`), so the timed function contains none of them. `main.c` compares all seven planes, then the final images, and prints the count and the first mismatch (x, y, expected, got) for each.

### Benchmark results

Average time of each version on the same image, processing only (loading and saving the image are not timed). "Time relative to 3×3 two-direction" is that version's average time divided by the 3×3 two-direction time in the same table.

The speedup columns compare only the three versions of the 5×5 four-direction operator (direct, optimized and AVX2), which compute the same output. The 3×3 and 5×5 two-direction operators compute different outputs, so their speedup cells are marked "-". Before the clamp to 255, the 5×5 two-direction sum is divided by 8 and the 5×5 four-direction sum by 16 (one shift each); the 3×3 two-direction output is not scaled (see "Aha" moment 4).

#### 512×512

| 512x512 1 | Average time | Time relative to 3×3 two-direction | Speedup over 5×5 four-direction (direct) | Speedup over 5×5 four-direction (optimized) |
| --- | --- | --- | --- | --- |
| 3×3 two-direction | 0.655ms | 1 | - | - |
| 5×5 two-direction | 2.186ms | 3.34× | - | - |
| 5×5 four-direction (direct) | 3.329ms | 5.08× | 1 | - |
| 5×5 four-direction (optimized) | 2.613ms | 3.99× | 1.27× | 1 |
| AVX2 | 0.123ms | 0.19× | 27.07× | 21.24× |

| 512x512 2 | Average time | Time relative to 3×3 two-direction | Speedup over 5×5 four-direction (direct) | Speedup over 5×5 four-direction (optimized) |
| --- | --- | --- | --- | --- |
| 3×3 two-direction | 0.694ms | 1 | - | - |
| 5×5 two-direction | 2.412ms | 3.48× | - | - |
| 5×5 four-direction (direct) | 3.508ms | 5.05× | 1 | - |
| 5×5 four-direction (optimized) | 2.664ms | 3.84× | 1.32× | 1 |
| AVX2 | 0.129ms | 0.19× | 27.19× | 20.65× |

| 512x512 3 | Average time | Time relative to 3×3 two-direction | Speedup over 5×5 four-direction (direct) | Speedup over 5×5 four-direction (optimized) |
| --- | --- | --- | --- | --- |
| 3×3 two-direction | 0.661ms | 1 | - | - |
| 5×5 two-direction | 2.313ms | 3.50× | - | - |
| 5×5 four-direction (direct) | 3.469ms | 5.25× | 1 | - |
| 5×5 four-direction (optimized) | 2.646ms | 4.00× | 1.31× | 1 |
| AVX2 | 0.124ms | 0.19× | 27.98× | 21.34× |

| 512x512 | 3x3 | 5x5 two-direction | 5×5 four-direction (direct) | 5×5 four-direction (optimized) | AVX2 |
| --- | --- | --- | --- | --- | --- |
|![input 1](results/input_1.png)|![3x3](results/sobel3x3_1.png)|![5x5 2-dir](results/sobel5x5_1.png)|![5x5 4-dir direct](results/sobel5x54dir_1.png)|![5x5 4-dir optimized](results/sobel5x54diropt_1.png) | ![AVX2](results/sobelavx_1.png) |
| ![input 2](results/input_2.png) | ![3x3](results/sobel3x3_2.png) | ![5x5 2-dir](results/sobel5x5_2.png) | ![5x5 4-dir direct](results/sobel5x54dir_2.png) | ![5x5 4-dir optimized](results/sobel5x54diropt_2.png) | ![AVX2](results/sobelavx_2.png) |
| ![input 3](results/input_3.png) | ![3x3](results/sobel3x3_3.png) | ![5x5 2-dir](results/sobel5x5_3.png) | ![5x5 4-dir direct](results/sobel5x54dir_3.png) | ![5x5 4-dir optimized](results/sobel5x54diropt_3.png) | ![AVX2](results/sobelavx_3.png) |

#### 1024×1024

| 1024x1024 1 | Average time | Time relative to 3×3 two-direction | Speedup over 5×5 four-direction (direct) | Speedup over 5×5 four-direction (optimized) |
| --- | --- | --- | --- | --- |
| 3×3 two-direction | 2.690ms | 1 | - | - |
| 5×5 two-direction | 9.388ms | 3.49× | - | - |
| 5×5 four-direction (direct) | 14.382ms | 5.35× | 1 | - |
| 5×5 four-direction (optimized) | 10.888ms | 4.05× | 1.32× | 1 |
| AVX2 | 0.648ms | 0.24× | 22.19× | 16.80× |

| 1024x1024 2 | Average time | Time relative to 3×3 two-direction | Speedup over 5×5 four-direction (direct) | Speedup over 5×5 four-direction (optimized) |
| --- | --- | --- | --- | --- |
| 3×3 two-direction | 2.669ms | 1 | - | - |
| 5×5 two-direction | 8.970ms | 3.36× | - | - |
| 5×5 four-direction (direct) | 13.619ms | 5.10× | 1 | - |
| 5×5 four-direction (optimized) | 10.497ms | 3.93× | 1.30× | 1 |
| AVX2 | 0.625ms | 0.23× | 21.79× | 16.80× |

| 1024x1024 3 | Average time | Time relative to 3×3 two-direction | Speedup over 5×5 four-direction (direct) | Speedup over 5×5 four-direction (optimized) |
| --- | --- | --- | --- | --- |
| 3×3 two-direction | 2.923ms | 1 | - | - |
| 5×5 two-direction | 8.955ms | 3.06× | - | - |
| 5×5 four-direction (direct) | 13.271ms | 4.54× | 1 | - |
| 5×5 four-direction (optimized) | 10.118ms | 3.46× | 1.31× | 1 |
| AVX2 | 0.609ms | 0.21× | 21.79× | 16.61× |

| 1024x1024 | 3x3 | 5x5 two-direction | 5×5 four-direction (direct) | 5×5 four-direction (optimized) | AVX2 |
| --- | --- | --- | --- | --- | --- |
|![input 4](results/input_4.png)|![3x3](results/sobel3x3_4.png)|![5x5 2-dir](results/sobel5x5_4.png)|![5x5 4-dir direct](results/sobel5x54dir_4.png)|![5x5 4-dir optimized](results/sobel5x54diropt_4.png) | ![AVX2](results/sobelavx_4.png) |
| ![input 5](results/input_5.png) | ![3x3](results/sobel3x3_5.png) | ![5x5 2-dir](results/sobel5x5_5.png) | ![5x5 4-dir direct](results/sobel5x54dir_5.png) | ![5x5 4-dir optimized](results/sobel5x54diropt_5.png) | ![AVX2](results/sobelavx_5.png) |
| ![input 6](results/input_6.png) | ![3x3](results/sobel3x3_6.png) | ![5x5 2-dir](results/sobel5x5_6.png) | ![5x5 4-dir direct](results/sobel5x54dir_6.png) | ![5x5 4-dir optimized](results/sobel5x54diropt_6.png) | ![AVX2](results/sobelavx_6.png) |

#### 2048×2048

| 2048x2048 1 | Average time | Time relative to 3×3 two-direction | Speedup over 5×5 four-direction (direct) | Speedup over 5×5 four-direction (optimized) |
| --- | --- | --- | --- | --- |
| 3×3 two-direction | 10.633ms | 1 | - | - |
| 5×5 two-direction | 37.678ms | 3.54× | - | - |
| 5×5 four-direction (direct) | 56.270ms | 5.29× | 1 | - |
| 5×5 four-direction (optimized) | 43.174ms | 4.06× | 1.30× | 1 |
| AVX2 | 2.727ms | 0.26× | 20.63× | 15.83× |

| 2048x2048 2 | Average time | Time relative to 3×3 two-direction | Speedup over 5×5 four-direction (direct) | Speedup over 5×5 four-direction (optimized) |
| --- | --- | --- | --- | --- |
| 3×3 two-direction | 11.168ms | 1 | - | - |
| 5×5 two-direction | 37.887ms | 3.39× | - | - |
| 5×5 four-direction (direct) | 57.675ms | 5.16× | 1 | - |
| 5×5 four-direction (optimized) | 42.338ms | 3.79× | 1.36× | 1 |
| AVX2 | 2.873ms | 0.26× | 20.07× | 14.74× |

| 2048x2048 3 | Average time | Time relative to 3×3 two-direction | Speedup over 5×5 four-direction (direct) | Speedup over 5×5 four-direction (optimized) |
| --- | --- | --- | --- | --- |
| 3×3 two-direction | 11.016ms | 1 | - | - |
| 5×5 two-direction | 36.828ms | 3.34× | - | - |
| 5×5 four-direction (direct) | 57.328ms | 5.20× | 1 | - |
| 5×5 four-direction (optimized) | 42.451ms | 3.85× | 1.35× | 1 |
| AVX2 | 2.659ms | 0.24× | 21.56× | 15.97× |

| 2048x2048 | 3x3 | 5x5 two-direction | 5×5 four-direction (direct) | 5×5 four-direction (optimized) | AVX2 |
| --- | --- | --- | --- | --- | --- |
|![input 7](results/input_7.png)|![3x3](results/sobel3x3_7.png)|![5x5 2-dir](results/sobel5x5_7.png)|![5x5 4-dir direct](results/sobel5x54dir_7.png)|![5x5 4-dir optimized](results/sobel5x54diropt_7.png) | ![AVX2](results/sobelavx_7.png) |
| ![input 8](results/input_8.png) | ![3x3](results/sobel3x3_8.png) | ![5x5 2-dir](results/sobel5x5_8.png) | ![5x5 4-dir direct](results/sobel5x54dir_8.png) | ![5x5 4-dir optimized](results/sobel5x54diropt_8.png) | ![AVX2](results/sobelavx_8.png) |
| ![input 9](results/input_9.png) | ![3x3](results/sobel3x3_9.png) | ![5x5 2-dir](results/sobel5x5_9.png) | ![5x5 4-dir direct](results/sobel5x54dir_9.png) | ![5x5 4-dir optimized](results/sobel5x54diropt_9.png) | ![AVX2](results/sobelavx_9.png) |

### What limited the speedup

Average time per pixel over the images of each size (time divided by the number of pixels):

| Size | Direct (ns/pixel) | Optimized (ns/pixel) | AVX2 (ns/pixel) |
| --- | --- | --- | --- |
| 512x512 | 13.1 | 10.1 | 0.48 |
| 1024x1024 | 13.1 | 10.0 | 0.60 |
| 2048x2048 | 13.6 | 10.2 | 0.66 |

The total speedup (direct / AVX2) is split into two parts: the transformations (direct / optimized scalar) and SIMD (optimized scalar / AVX2). The total is the two multiplied together.

| Size | Transformations | SIMD | Total |
| --- | --- | --- | --- |
| 512x512 | 1.30× | 21.07× | 27.41× |
| 1024x1024 | 1.31× | 16.74× | 21.93× |
| 2048x2048 | 1.34× | 15.49× | 20.74× |

- **The transformations gave 1.30× to 1.34×.** The direct version applies four full 5×5 filters (100 multiply-adds per pixel as written). The optimized version needs far fewer multiplications, but it writes intermediate values to row buffers and reads them back: for each output pixel it reads 13 values from the ring buffers (5 for Gx, 4 for Gy, 2 from A and 2 from B for S) and 4 from V0 and V1 for D. For each output row it also writes 2 values per column to V0 and V1, and for each input row it writes 4 ring values per interior column.
- **SIMD works on 16 pixels at a time, not 32.** The input is 8-bit, but the gradients do not fit in 8 bits (a single gradient can reach 12,240 = 255 × 48), so the AVX2 version works on 16 `int16` lanes per 256-bit register.
- **The SIMD speedup goes down as the image gets bigger.** It is 21.1× at 512×512, 16.7× at 1024×1024 and 15.5× at 2048×2048. Per pixel, the optimized scalar version goes from 10.1 ns to 10.2 ns (1% more) from 512×512 to 2048×2048, while the AVX2 version goes from 0.48 ns to 0.66 ns (38% more).
- **Everything runs on one core.** All versions are single-threaded, so the total speedup (about 20× to 27×) comes only from the transformations and SIMD. Splitting the image rows across the CPU cores could be a next step, but it is outside the scope of this project.

### Build and run (final code)

Needs Visual Studio (C/C++ workload, for `cl`) and NASM on the PATH. Python is needed for `bench.py` and `opencv_check.py`; `opencv-python` and `numpy` are only needed for `opencv_check.py`.

1. Open a command prompt with the 64-bit compiler: **x64 Native Tools Command Prompt for VS**, or a normal `cmd` window followed by
   `call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"` (adjust the path to your Visual Studio version). Check with `cl`: it must say **for x64**.
2. From a `build` folder inside the project:
   ```
   nasm -f win64 ..\sobel5x5_4dir_avx2.asm -o sobel_avx2.obj
   cl /nologo /O2 /W3 ..\main.c ..\sobel3x3_2dir.c ..\sobel5x5_2dir.c ..\sobel5x5_4dir_direct.c ..\sobel5x5_4dir_opt.c sobel_avx2.obj /Fe:sobel.exe
   ```
   `/O2` is the optimization level used for all the timings. Add `/Qvec-report:2` to see the vectorizer report: every loop in `sobel5x5_4dir_opt.c` must say "not vectorized due to reason '1400'" (the `#pragma loop(no_vector)`).
3. Run:

| Command | What it does |
| --- | --- |
| `sobel.exe --selftest` | 8×8 hand-checked image (expected values from the worked example), then all six gradients, the sum before the clamp and the final image of the optimized and AVX2 versions against direct, on 21 awkward sizes (1×1, 3×3, 5×5, widths under 16 and not multiples of 16, ...) with random pixels, full range and low contrast |
| `sobel.exe ..\results\input_2.png 30 2` | gradient checks and image checks on one image, saves the five outputs as `<version>_2.png`, times each version 30 times and prints the speedups |
| `python ..\opencv_check.py ..\results\input_2.png . 2` | compares the saved 3×3, 5×5 and 5×5 four-direction outputs with OpenCV `Sobel` and `filter2D` on interior pixels (run the line above first) |
| `python ..\opencv_check.py --all ..\results .` | the same for every `input_N.png` (needs `sobel.exe` run with each tag N) |
| `python ..\bench.py ..\results 30` | runs every `input_N.png`, stops if any check fails, prints the timing tables in Markdown and writes them to `benchmarks.md` |

The program exits with code 0 when every check passes and 2 when any fails.

---
### Execution Screenshots
| 512x512 | 1024x1024 | 2048x2048 |
| --- | --- | --- |
|![512](execution_images/512_exe.png)|![1024](execution_images/1024_exe.png)|![2048](execution_images/2048_exe.png)|

| Self-test (`sobel.exe --selftest`) | OpenCV check (`opencv_check.py --all`) |
| --- | --- |
|![self-test](execution_images/selftest.png)|![OpenCV check](execution_images/opencv_check.png)|

---
### Third Milestone (Week 13) 

- [x] Benchmark direct scalar, optimized scalar and AVX2 on all test images and fill in the results tables, including the split of the gain between the transformations and SIMD
- [x] Write up the results and what limited the speedup

---
## Part 2: Mid-Project Milestone (Week 10)

### Presentation

[Milestone#2 Presentation](https://drive.google.com/file/d/1t9UplLL3xONaQYwMVYZYWWr_iRua6qwN/view?usp=sharing)

 
### Checklist
 
- [x] Read and write PNG images in C (stb_image and stb_image_write)
- [x] <mark>Scalar 3×3, 5×5 two-direction and 5×5 four-direction direct (diagonals computed from the 25 weights), checked against OpenCV and the hand-checked values</mark>
- [x] <mark>Optimized scalar 5×5 four-direction (separable Gx and Gy, S and D, max form), with all six raw gradients matched to the direct version before clamping</mark>
- [x] <mark>AVX2 Gx and Gy for the 5×5 operator, matched to the direct version's Gx and Gy before clamping</mark>

---

## Part 3: Proposal (Week 6)

### Presentation pitch of the proposed project
[Watch the project proposal video](https://drive.google.com/file/d/1-72TuUAJVy37nJjmVDsZhd3dUHP6azdz/view?usp=sharing)

[PPT](https://canva.link/cnkb406mfp4stuf)

### Proposed Algorithm
#### 5×5
The filters of the four-directional 5×5 Sobel operator are defined as follows [1]. The paper names the two diagonal filters Gd and Gdt without saying which is the 45° one and which is the 135° one, so they are not labelled with angles here:

Horizontal Gradient (0°)

$$
G_x =
\begin{bmatrix}
-1 & -2 & 0 & 2 & 1 \\
-4 & -8 & 0 & 8 & 4 \\
-6 & -12 & 0 & 12 & 6 \\
-4 & -8 & 0 & 8 & 4 \\
-1 & -2 & 0 & 2 & 1
\end{bmatrix} * I
$$

Vertical Gradient (90°)

$$
G_y =
\begin{bmatrix}
-1 & -4 & -6 & -4 & -1 \\
-2 & -8 & -12 & -8 & -2 \\
0 & 0 & 0 & 0 & 0 \\
2 & 8 & 12 & 8 & 2 \\
1 & 4 & 6 & 4 & 1
\end{bmatrix} * I
$$

Diagonal Gradient (Gd)

$$
G_d =
\begin{bmatrix}
-6 & -4 & -1 & -2 & 0 \\
-4 & -12 & -8 & 0 & 2 \\
-1 & -8 & 0 & 8 & 1 \\
-2 & 0 & 8 & 12 & 4 \\
0 & 2 & 1 & 4 & 6
\end{bmatrix} * I
$$

Diagonal Gradient (Gdt)

$$
G_{dt} =
\begin{bmatrix}
0 & -2 & -1 & -4 & -6 \\
2 & 0 & -8 & -12 & -4 \\
1 & 8 & 0 & -8 & -1 \\
4 & 12 & 8 & 0 & -2 \\
6 & 4 & 1 & 2 & 0
\end{bmatrix} * I
$$

Final results are aggregated as follows, and capped at 255:

$$
G = \min(255,\ |G_x| + |G_y| + |G_d| + |G_{dt}|)
$$

The 5×5 two-direction operator uses only $G_x$ and $G_y$, with $G = \min(255,\ |G_x| + |G_y|)$.

Chang et al. [1] combine the directions with the square root of the sum of squares, $G = \sqrt{G_x^2 + G_y^2 + G_d^2 + G_{dt}^2}$. This project uses the sum of absolute values instead. The absolute value is needed because a gradient can be negative, and opposite signs would otherwise cancel each other. A sum is used instead of a square root so every step stays in integer arithmetic, the scalar and AVX2 outputs can be compared exactly, and AVX2 can process 16 pixels per step without a floating-point conversion. The sum only approximates the true gradient magnitude, so its values are larger than the square root version and vary somewhat with edge direction. This is acceptable because the project compares speed and agreement between versions, not edge quality. A four-direction 5×5 operator needs about eight times the arithmetic of the two-direction 3×3 operator [1]. Shi and Zhao [2] go further to 16 directions; this project stops at four. Canny edge detection, which uses Sobel as its gradient step, is outside the scope of this project.

##### Separate Convolution for G_x and G_y
G_x and G_y can be expressed as the outer product of two 1-D vectors:

$$
G_x =
\begin{bmatrix}
1 \\
4 \\
6 \\
4 \\
1
\end{bmatrix}
\times
\begin{bmatrix}
-1 & -2 & 0 & 2 & 1
\end{bmatrix}
$$

$$
G_y =
\begin{bmatrix}
-1 \\
-2 \\
0 \\
2 \\
1
\end{bmatrix}
\times
\begin{bmatrix}
1 & 4 & 6 & 4 & 1
\end{bmatrix}
$$

This means that each gradient can be computed first by applying the row vector horizontally across every row, then applying the column vector vertically to the intermediate results. The separable form produces uniform and repeating weight patterns which exposes the data-level parallelism needed for SIMD execution. AVX2 can apply these identical weights to 16 output positions at once, because each pixel is widened to 16 bits and a 256-bit YMM register holds 16 of them.

##### Sum-Difference Transformation for Diagonals
Gd and Gdt are not separable, so the project applies the sum-difference method from [1] in the AVX2 version. Instead of filtering with Gd and Gdt, the image is filtered with their sum and difference kernels:

$$
\begin{aligned}
S &= G_d + G_{dt} \\
D &= G_d - G_{dt}
\end{aligned}
$$

The kernel that produces S is:

$$
S =
\begin{bmatrix}
-6 & -6 & -2 & -6 & -6 \\
-2 & -12 & -16 & -12 & -2 \\
0 & 0 & 0 & 0 & 0 \\
2 & 12 & 16 & 12 & 2 \\
6 & 6 & 2 & 6 & 6
\end{bmatrix}
$$

The middle row contains only zeros, so its contribution is skipped entirely. Moreover, row 0 = -row 4 and row 1 = -row 3, so each of the two distinct rows is filtered horizontally once and reused with a sign flip. Writing A for the horizontal result of row 0's weights (-6 -6 -2 -6 -6) and B for the horizontal result of row 1's weights (-2 -12 -16 -12 -2), the response at row y is

$$
S(y) = A(y-2) + B(y-1) - B(y+1) - A(y+2)
$$

The kernel that produces D is:

$$
D =
\begin{bmatrix}
-6 & -2 & 0 & 2 & 6 \\
-6 & -12 & 0 & 12 & 6 \\
-2 & -16 & 0 & 16 & 2 \\
-6 & -12 & 0 & 12 & 6 \\
-6 & -2 & 0 & 2 & 6
\end{bmatrix}
$$

The middle column contains only zeros, so its contribution is skipped entirely. Moreover, col 0 = -col 4 and col 1 = -col 3. D is the transpose of S, so the same weights are applied vertically first. Writing V0 for the vertical result of column 0's weights (-6 -6 -2 -6 -6) and V1 for the vertical result of column 1's weights (-2 -12 -16 -12 -2), the response at column x is

$$
D(x) = V0(x-2) - V0(x+2) + V1(x-1) - V1(x+1)
$$

S and D are still two 5×5 filters, but each needs only two distinct 1-D weight sets and four additions or subtractions in its second pass, instead of a full 25-tap sum. The original responses are recovered as

$$
G_d = \frac{S + D}{2}, \qquad G_{dt} = \frac{S - D}{2}
$$

Every entry of S and D is even, so S + D and S − D are even and the division by 2 is exact in integer arithmetic.

**Combining without recovering Gd and Gdt.** For any two numbers a and b, |a| + |b| = max(|a + b|, |a − b|). Applied to the diagonal responses, this gives

$$
|G_d| + |G_{dt}| = \max(|S|,\ |D|)
$$

so the final result can be written, with no halving step, as

$$
G = \min(255,\ |G_x| + |G_y| + \max(|S|,\ |D|))
$$

The AVX2 version uses this form. Gd and Gdt are still recovered with the formulas above in the test build, so each can be compared with the direct scalar version on its own (see Verification).

<mark>**Two scalar versions of the 5×5 four-direction operator.**</mark>
- <mark>**Direct (reference).** Computes Gx, Gy, Gd and Gdt from their 25 weights, exactly as printed in [1]. It uses none of the transformations above, so it is independent of the derivation. Every other version is checked against it, and a match also confirms that the sum-difference derivation and the kernels are correct.</mark>
- <mark>**Optimized (speed baseline).** Uses the same transformations as the AVX2 version: separable Gx and Gy, S and D with the A, B, V0 and V1 row buffers, and the max form of the diagonal term, with the same buffers, border rule and tail handling, one pixel at a time. AVX2 is timed against this version, so the speedup shows only the gain from SIMD. It is built so the compiler does not vectorize it (see Benchmarks).</mark>

#### 3×3 for C implementation
The standard 3×3 two-directional Sobel operator serves as our baseline for correctness and performance comparison. It uses only horizontal and vertical gradients:

Horizontal Gradient (0°)

$$
G_x =
\begin{bmatrix}
-1 & 0 & 1 \\
-2 & 0 & 2 \\
-1 & 0 & 1 \\
\end{bmatrix} * I
$$

Vertical Gradient (90°)

$$
G_y =
\begin{bmatrix}
-1 & -2 & -1 \\
0 & 0 & 0 \\
1 & 2 & 1 \\
\end{bmatrix} * I
$$

Final results are aggregated as follows, and capped at 255:

$$
G = \min(255,\ |G_x| + |G_y|)
$$

### Implementation of the Proposed Project
| Phase | Deliverables |
|---|---|
| **1. Basic Version** | Implement the 3×3 two-direction, 5×5 two-direction and 5×5 four-direction operators in standard C, with Gd and Gdt computed directly from their weights <mark>(the direct reference)</mark>. Verify the horizontal and vertical gradients against OpenCV `Sobel` and the diagonal gradients against OpenCV `filter2D`. |
| <mark>**2. Optimized Scalar**</mark> | <mark>Write the 5×5 four-direction operator in scalar C with the same transformations as the AVX2 version (separable Gx and Gy, S and D, row buffers, max form). Check every gradient against the direct version. This is the speed baseline for AVX2.</mark> |
| **3. AVX2 Optimization** | Write the 5×5 four-direction operator in AVX2 assembly (NASM): separable Gx and Gy, and S and D with the sum-difference transformation for the diagonals. |
| <mark>**4. Testing and Comparison**</mark> | <mark>Compare every gradient, then the final image, of the optimized scalar and AVX2 versions against the direct version. Time the direct, optimized scalar and AVX2 versions of the 5×5 four-direction operator, and the 3×3 two-direction and 5×5 two-direction operators, using images of sizes 512×512, 1024×1024, and 2048×2048. Speedup of AVX2 is measured against the optimized scalar version.</mark> |
| **5. Final Output** | Provide the working source code and a report of the performance results. |

#### Inputs
 
- A PNG image, read with stb_image [7] and converted to 8-bit grayscale when it is loaded. The width and height come from the file.
- <mark>The operator to run: 3×3 two-direction, 5×5 two-direction, 5×5 four-direction direct or 5×5 four-direction optimized in scalar C, or 5×5 four-direction in AVX2.</mark>
- <mark>A test mode that also writes out the raw gradients (see Verification).</mark>
- Test images at 512×512, 1024×1024 and 2048×2048, the sizes used in [1].

stb_image and stb_image_write [7] are small single-header C libraries. stb_image reads a PNG file into an array of pixel values, one byte per pixel when loaded as grayscale. stb_image_write saves an array of pixel values back out as a PNG. This keeps the PNG format out of the program, so every version works on a plain array of bytes.
 
#### Outputs
 
- <mark>The Sobel edge image (0–255), written as a PNG, from the scalar version of each operator, from the optimized scalar version and from the AVX2 version of the 5×5 four-direction operator.</mark>
- <mark>A mismatch report for each gradient (Gx, Gy, S, D, Gd, Gdt) and for the final image: the number of differing pixels for the optimized scalar and AVX2 versions against the direct version, and the first mismatch.</mark>
- <mark>Timing tables: scalar time for each operator and image size, and direct, optimized scalar and AVX2 time and speedup for the 5×5 four-direction operator.</mark>

#### Implementation Versions

| Version |
|---|
| **1. 3×3 2-Direction Sobel (C)** |
| **2. 5×5 2-Direction Sobel (C)** | 
| <mark>**3. 5×5 4-Direction Sobel (C, direct reference)**</mark> |
| <mark>**4. 5×5 4-Direction Sobel (C, optimized scalar)**</mark> |
| **5. 5×5 4-Direction Sobel (AVX2/SIMD)** |

### Related work
 
| Work | Operator and platform | What it reports | How this project differs |
| --- | --- | --- | --- |
| Chang et al. [1] | 5×5 four-direction, CUDA on a Jetson AGX Xavier and a GTX 1650Ti | 6.7× and 13× over OpenCV-GPU, and 1.6× to 1.9× over its own global memory kernel | Targets CPU SIMD instead of a GPU, and applies the same sum-difference idea to the diagonal filters with 16-bit AVX2 lanes. The paper gives equations but no source code, so the AVX2 routines are written from its equations |
| Shi and Zhao [2] | 16-direction 5×5 on satellite images, with denoising and thresholding | Edge accuracy (MAE, MSE, NMSE, SNR, PSNR, FOM and AUC), no execution times | Uses multiple directions only as motivation. Reports speed, not accuracy, and does not denoise or threshold |
| Gadler [3] | 3×3 two-direction in C, OpenCV and CUDA on an MX 150 and a GTX 1080 | Computation time of C and CUDA versions, with file I/O taking most of the total time | Adds an AVX2 version, the 5×5 operators and four directions, and, like [3], keeps file I/O out of the computation time |
| Simd library [4] | SIMD-optimized image functions for x86 and ARM, including Sobel functions | Library functions | Hand-written AVX2 assembly of the 5×5 four-direction operator |
 
None of the sources above implements the four-direction 5×5 operator with SIMD instructions, as far as our search found. The AVX2 version of 5×5 four-directional Sobel is therefore the part of this project that differs most from existing work.
 
### Parallelization plan
 
Only the 5×5 four-direction operator is parallelized, with AVX2. The 3×3 and 5×5 two-direction operators, <mark>the direct reference and the optimized scalar version</mark> stay scalar and serve as baselines. In the four-direction operator, the four filters (Gx, Gy, S and D) and the combine and clamp step are parallelized. Each output pixel depends only on its own neighbourhood in the input, so no output depends on another output.
 
#### AVX2 pattern, shown on the 3×3 operator
 
The 3×3 operator is not implemented in AVX2. It is shown here because the 5×5 four-direction code uses the same widen, add and pack pattern.
 
Each vector step handles 16 output pixels at once. Pixels are 8-bit, but the sums go above 255 and below 0 before the final clamp, so each pixel is widened to `int16`, and a 256-bit `ymm` register holds 16 of them. That is enough room for every 3×3 Sobel intermediate. The 256-bit integer instructions below need AVX2; the original AVX only widened floating-point operations to 256 bits. The instructions are described in [6].
 
| Step | Instruction | Why |
| --- | --- | --- |
| Load and widen 16 pixels | `vpmovzxbw ymm, m128` | Reads 16 `uint8` pixels and widens them to `int16` in one instruction |
| Left, centre and right neighbours | three loads at x−1, x, x+1 | Unaligned loads replace any shuffling |
| Weight of 2 | `vpaddw` of a value with itself | Doubles the middle row or column term |
| Gx and Gy sums | `vpaddw`, `vpsubw` | Gx and Gy stay within −1020 to 1020, so `int16` never overflows |
| Absolute value | `vpabsw` | Gives abs(Gx) and abs(Gy) |
| abs(Gx) + abs(Gy) | `vpaddw` | Largest value is 2040, still within `int16` |
| Clamp to 255 and narrow | `vpackuswb` | Saturates `int16` to 0–255 as it narrows to `uint8` |
| Restore pixel order | `vpermq` | The pack works inside each 128-bit lane, so the two halves come out interleaved |
 
#### AVX2, 5×5 four-direction operator
 
The 5×5 weights also fit in `int16`. The largest single gradient is 12240 (48 × 255) for Gx, Gy, Gd and Gdt. The largest S or D response is 17850 (70 × 255, where 70 is the sum of the positive weights), which also fits. The sum |Gx| + |Gy| + max(|S|, |D|) is at most 42330, which fits in `uint16` but not in `int16`. Intermediate sums may wrap in `int16` without harm, because two's complement addition is exact modulo 2^16 and every final value fits.
 
| Step | Instruction | Why |
| --- | --- | --- |
| Gx, horizontal pass on each row | four loads at x−2, x−1, x+1, x+2 (`vpmovzxbw`), `vpsubw`, `vpaddw` | Difference weights are −1 −2 0 2 1. The centre weight is 0, so only four loads are needed, and the weight of 2 is a `vpaddw` of a value with itself |
| Gy, horizontal pass on each row | five loads at x−2 to x+2, `vpaddw`, `vpsllw` | Smoothing weights are 1 4 6 4 1. The weight of 4 is a left shift by 2, and the weight of 6 is 4 times the value plus 2 times the value |
| S, horizontal pass on each row (A and B) | five loads at x−2 to x+2, `vpaddw` of the symmetric pairs, `vpmullw` with broadcast constants (or shift-add) | A uses weights −6 −6 −2 −6 −6 and B uses −2 −12 −16 −12 −2. Both are symmetric, so the four outer pixels are summed first and then scaled. The two results are stored as separate `int16` row buffers |
| Row buffers | Gx, Gy, A and B results stored as `int16` rows in memory | Each row is filtered once and reused by the five output rows that need it |
| Gx and Gy, vertical pass | `vpsubw`, `vpaddw`, `vpsllw` over five row results | Gx smooths down the rows with 1 4 6 4 1. Gy takes the difference −1 −2 0 2 1 down the rows |
| S, vertical pass | `vpaddw`, `vpsubw` over four row-buffer reads | S(y) = A(y−2) + B(y−1) − B(y+1) − A(y+2). The middle row is skipped |
| D, vertical pass on each input row (V0 and V1) | five row loads, `vpaddw` of the symmetric pairs, `vpmullw` with broadcast constants (or shift-add) | D is the transpose of S, so the same weights are applied down the rows first. V0 and V1 are stored as `int16` row buffers |
| D, horizontal pass | four unaligned loads of V0 at x−2, x+2 and V1 at x−1, x+1, then `vpsubw`, `vpaddw` | D(x) = V0(x−2) − V0(x+2) + V1(x−1) − V1(x+1). The middle column is skipped |
| Absolute value | `vpabsw` on Gx, Gy, S and D | Gives \|Gx\|, \|Gy\|, \|S\| and \|D\| |
| Diagonal term | `vpmaxsw` of \|S\| and \|D\| | \|Gd\| + \|Gdt\| = max(\|S\|, \|D\|), so no halving is needed. Both inputs are non-negative and at most 17850, so a signed maximum is safe |
| Sum | `vpaddw` | \|Gx\| + \|Gy\| + the diagonal term, kept as `uint16` |
| Clamp to 255 and narrow | `vpminuw` with 255, then `vpackuswb` | Clamp first, because `vpackuswb` reads its input as signed and a sum above 32767 would become 0 |
| Restore pixel order | `vpermq` | Same reason as in the 3×3 table |
| <mark>Test build only: store raw gradients, recover Gd and Gdt</mark> | <mark>store Gx, Gy, S and D as `int16` before the absolute value; `vpaddw`, `vpsubw`, then `vpsraw` by 1</mark> | <mark>(S + D) / 2 and (S − D) / 2 are exact because S and D are even. The stored buffers are compared with the direct version before any clamping (see Verification). The timed build skips this</mark> |

**Calling convention.** On Windows x64, `xmm6` to `xmm15` are callee-saved. The assembly routine saves and restores any of them it uses, and executes `vzeroupper` before returning.

#### Borders, tail pixels and buffers
 
- **Borders.** The first version leaves the output border at 0 (skip), and the scalar versions do the same so all versions compare exactly. The border is 1 pixel wide for the 3×3 operator and 2 pixels wide for the 5×5 operators. Zero, replicate and reflect are options to add later.
- **Tail pixels.** When the width is not a multiple of 16, the last partial block is finished by the scalar loop. A vector block is used only when its 16 outputs and their 2-pixel margins all lie inside the row.
- **Buffers.** Input and output are separate arrays, so a row is never overwritten while a neighbouring row still needs it. The row buffers for Gx, Gy, A, B, V0 and V1 are separate `int16` arrays.

#### Not parallelized
 
- <mark>The 3×3 and 5×5 two-direction operators, the direct reference and the optimized scalar version, which stay scalar.</mark>
- Reading and writing the PNG, and the grayscale conversion done when the image is loaded.
- The border pixels, which stay 0, and the tail of each row, which the scalar loop finishes.
- The verification and timing code.

### Target platform
 
- **Processor:** an x86-64 CPU with AVX2. The exact model is recorded with the benchmark results.
- **System and tools:** Windows 11, with Visual Studio for the C code and NASM for the assembly.
- **Languages:** C for PNG reading and writing (stb_image and stb_image_write), the scalar baselines, verification and timing; NASM x86-64 assembly for the AVX2 version.

## AI Usage

The group used Claude AI, by Anthropic in the making of the project for the following:
 
- **Revising this README.** Claude AI helped reword and restructure sections, make the notation and references consistent, and update the document when the project scope changed throughout revisions.
- **Double-checking against the papers.** The AI was given source papers, which it used to check the kernel values, the numbers attributed to each paper, and the claims in the related work table. It also checked the overflow bounds and the sum-difference formulas, including a numerical check of the S and D kernels.
- **Suggesting syntax for the parallelism plan.** Claude AI suggested AVX2 instructions and the order of steps for the plan above (for example, `vpmovzxbw`, `vpabsw`, `vpminuw` before `vpackuswb`, and `vpermq`). These suggestions were based on Intel Intrinsics Guide [6] and will be tested against the direct scalar version before being used.
- **Coding, Testing, Analysis** Claude AI was utilized to guide the group in writing and understanding the main and testing codes. It was also used to help deepen understanding and analysis of the results.
- **Video Visualization** Claude AI was used to generate animations for the video presentation for visualization purposes.

## References
 
[1] Q. Chang, X. Li, Y. Li and J. Miyazaki, "Multi-directional Sobel operator kernel on GPUs," *Journal of Parallel and Distributed Computing*, vol. 177, pp. 160–170, 2023, doi: 10.1016/j.jpdc.2023.03.004. Also available as arXiv:2305.00515.
 
[2] L. Shi and Y. Zhao, "Edge detection of high-resolution remote sensing image based on multi-directional improved Sobel operator," *IEEE Access*, vol. 11, pp. 135979–135993, 2023, doi: 10.1109/ACCESS.2023.3338355.
 
[3] D. Gadler, "A comparison of the Sobel filter in C, OpenCV and CUDA," course report, Programming Tools for Parallel and Distributed Systems, University of Pisa, 2019. Code: https://github.com/DanyEle/Sobel_Filter
 
[4] ermig1979, "Simd Library," GitHub repository. https://github.com/ermig1979/Simd (accessed Oct. 2026).
 
[5] OpenCV, `Sobel` and `filter2D` functions, imgproc module documentation. https://docs.opencv.org (accessed Oct. 2026).
 
[6] Intel, "Intel Intrinsics Guide." https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html (accessed Oct. 2026).
 
[7] S. Barrett, "stb_image and stb_image_write," GitHub repository. https://github.com/nothings/stb (accessed Oct. 2026).

[8] USC Signal and Image Processing Institute, "USC-SIPI image database." https://sipi.usc.edu/database/database.php (accessed Dec. 1, 2026).
