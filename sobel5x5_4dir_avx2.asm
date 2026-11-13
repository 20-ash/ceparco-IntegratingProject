default rel
bits 64

global sobel5x5_4dir_avx2
; ---- geometry of the vector part ------------------------------------------------
LANES        equ  16                          ; pixels (int16 lanes) per step
LANE_SHIFT   equ  4                           ; log2(LANES)
SLOT_BYTES   equ  32                          ; one vector of int16
SLOT_SHIFT   equ  5                           ; log2(SLOT_BYTES)
TYPE_BYTES   equ  (5 * SLOT_BYTES)            ; the 5 ring slots of one type (hx, hy, A or B)
BLOCK_BYTES  equ  (4 * TYPE_BYTES)            ; all 4 types for one block of LANES columns
T_HX         equ  0
T_HY         equ  TYPE_BYTES
T_A          equ  (2 * TYPE_BYTES)
T_B          equ  (3 * TYPE_BYTES)

; ---- stack frame (locals) ---------------------------------------------------------
L_SRC        equ  0
L_DST        equ  8
L_W          equ  16
L_H          equ  24
L_NB         equ  32                          ; blocks per row = ceil((w - 4) / LANES), 0 if the row is too narrow
L_RING       equ  40
L_V0         equ  48
L_V1         equ  56
L_Y          equ  64                          ; current output row
L_ROWP       equ  72                          ; -> src row y-2
L_DSTP       equ  80                          ; -> dst row y
L_S0         equ  88                          ; ring slot of the OLDEST row (y-2)
L_XMM        equ  96                          ; saved xmm6..xmm11 (6 * 16 bytes)
FRAME        equ  200                         ; 8 pushes + return address + 200 = multiple of 16

; =============================================================================
; the 25 weights of Gx, Gy, Gd, Gdt for the scalar part (row-major, 4 bytes per tap)
; =============================================================================
section .rdata align=16
sobel5_taps:
        db   -1,   -1,   -6,    0             ; row 0, col 0
        db   -2,   -4,   -4,   -2             ; row 0, col 1
        db    0,   -6,   -1,   -1             ; row 0, col 2
        db    2,   -4,   -2,   -4             ; row 0, col 3
        db    1,   -1,    0,   -6             ; row 0, col 4
        db   -4,   -2,   -4,    2             ; row 1, col 0
        db   -8,   -8,  -12,    0             ; row 1, col 1
        db    0,  -12,   -8,   -8             ; row 1, col 2
        db    8,   -8,    0,  -12             ; row 1, col 3
        db    4,   -2,    2,   -4             ; row 1, col 4
        db   -6,    0,   -1,    1             ; row 2, col 0
        db  -12,    0,   -8,    8             ; row 2, col 1
        db    0,    0,    0,    0             ; row 2, col 2
        db   12,    0,    8,   -8             ; row 2, col 3
        db    6,    0,    1,   -1             ; row 2, col 4
        db   -4,    2,   -2,    4             ; row 3, col 0
        db   -8,    8,    0,   12             ; row 3, col 1
        db    0,   12,    8,    8             ; row 3, col 2
        db    8,    8,   12,    0             ; row 3, col 3
        db    4,    2,    4,   -2             ; row 3, col 4
        db   -1,    1,    0,    6             ; row 4, col 0
        db   -2,    4,    2,    4             ; row 4, col 1
        db    0,    6,    1,    1             ; row 4, col 2
        db    2,    4,    4,    2             ; row 4, col 3
        db    1,    1,    6,    0             ; row 4, col 4

section .text
sobel5x5_4dir_avx2:
        mov     rax, [rsp + 40]               ; 5th argument (scratch), read before the pushes
        push    rbx                           ; rbx, rbp, rdi, rsi, r12-r15 are callee-saved in Win64
        push    rbp
        push    rdi
        push    rsi
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, FRAME
        vmovdqu [rsp + L_XMM +  0], xmm6      ; xmm6..xmm15 are callee-saved too (only 6..11 are used)
        vmovdqu [rsp + L_XMM + 16], xmm7
        vmovdqu [rsp + L_XMM + 32], xmm8
        vmovdqu [rsp + L_XMM + 48], xmm9
        vmovdqu [rsp + L_XMM + 64], xmm10
        vmovdqu [rsp + L_XMM + 80], xmm11

        mov     r8d, r8d                      ; upper 32 bits of int arguments are undefined
        mov     r9d, r9d
        mov     [rsp + L_SRC], rcx
        mov     [rsp + L_DST], rdx
        mov     [rsp + L_W], r8
        mov     [rsp + L_H], r9
        cmp     r8, 5                         ; no interior -> everything is border
        jb      .all_zero
        cmp     r9, 5
        jb      .all_zero

        ; ---- carve the scratch memory ----------------------------------------------------
        add     rax, 31
        and     rax, -32                      ; align to 32 bytes
        lea     r10, [r8 - 4]                 ; interior width
        xor     r11d, r11d                    ; nb = 0 if the interior is narrower than one block
        cmp     r10, LANES
        jb      .nbset
        lea     r11, [r10 + LANES - 1]
        shr     r11, LANE_SHIFT               ; nb = ceil((w - 4) / LANES); the last block overlaps
.nbset:
        mov     [rsp + L_NB], r11
        mov     [rsp + L_RING], rax
        imul    r11, r11, BLOCK_BYTES
        add     rax, r11
        mov     [rsp + L_V0], rax             ; V0 row follows the ring
        lea     r11, [r8*2 + 31]
        and     r11, -32
        add     rax, r11
        mov     [rsp + L_V1], rax             ; V1 row follows V0

        ; ---- zero the 2 top rows and the 2 bottom rows -----------------------------------
        mov     rdi, rdx
        lea     rcx, [r8*2]
        xor     eax, eax
        rep stosb
        lea     rax, [r9 - 2]
        imul    rax, r8
        mov     rdi, [rsp + L_DST]
        add     rdi, rax
        lea     rcx, [r8*2]
        xor     eax, eax
        rep stosb

        ; ---- loop state ----------------------------------------------------------------------
        mov     qword [rsp + L_Y], 2
        mov     rax, [rsp + L_SRC]
        mov     [rsp + L_ROWP], rax           ; row y-2 = row 0
        mov     rax, [rsp + L_DST]
        lea     rax, [rax + r8*2]
        mov     [rsp + L_DSTP], rax           ; dst row 2
        mov     qword [rsp + L_S0], 0

        mov     eax, 255                      ; ymm11 = 255 in every 16-bit lane
        vmovd   xmm11, eax
        vpbroadcastw ymm11, xmm11

        cmp     qword [rsp + L_NB], 0         ; nothing for the vector part if the row is too narrow
        je      .rowloop

        ; ---- prefill the ring with input rows 0..3 (row r goes to slot r) ---------------------
        imul    r12, [rsp + L_NB], BLOCK_BYTES
        mov     rsi, [rsp + L_SRC]
        mov     rdi, [rsp + L_RING]
        lea     r11, [r8 - 2 - LANES]         ; x of the last block
        mov     ebx, 4
.prefill:
        call    .hpass
        add     rsi, r8
        add     rdi, SLOT_BYTES
        dec     ebx
        jnz     .prefill

; =============================================================================
; one output row y per iteration, y = 2 .. h-3
; =============================================================================
.rowloop:
        mov     rax, [rsp + L_Y]
        mov     rcx, [rsp + L_H]
        sub     rcx, 2
        cmp     rax, rcx
        jae     .done
        mov     r8, [rsp + L_W]

        mov     rdi, [rsp + L_DSTP]           ; left and right border pixels of this row
        mov     word [rdi], 0
        mov     word [rdi + r8 - 2], 0

        mov     r12, [rsp + L_NB]
        test    r12, r12
        jz      .tail                         ; narrow row: scalar only

        ; ---- horizontal pass of the NEW row y+2 into ring slot (s0 + 4) mod 5 -----------------
        mov     rsi, [rsp + L_ROWP]
        lea     rax, [r8*4]
        add     rsi, rax                      ; rsi = src row y+2
        mov     eax, [rsp + L_S0]
        lea     ecx, [rax - 1]
        mov     edx, 4
        test    eax, eax
        cmovz   ecx, edx                      ; new slot = (s0 + 4) mod 5
        shl     ecx, SLOT_SHIFT
        mov     rdi, [rsp + L_RING]
        add     rdi, rcx                      ; rdi = ring + slot * SLOT_BYTES
        imul    r12, r12, BLOCK_BYTES
        lea     r11, [r8 - 2 - LANES]         ; x of the last block
        call    .hpass

        ; ---- vertical pass for D: V0 and V1 of this output row -------------------------------
        mov     rbx, [rsp + L_ROWP]           ; five source row pointers y-2 .. y+2
        lea     rbp, [rbx + r8]
        lea     r13, [rbp + r8]
        lea     r14, [r13 + r8]
        lea     r15, [r14 + r8]
        mov     r10, [rsp + L_V0]
        mov     r11, [rsp + L_V1]
        lea     r12, [r8 + LANES - 1]
        shr     r12, LANE_SHIFT               ; number of V blocks = ceil(w / LANES)
        lea     rdx, [r8 - LANES]             ; column of the last (overlapping) V block
        call    .vpass

        ; ---- combine: Gx, Gy, S from the ring, D from V0/V1 -----------------------------------
        mov     rdi, [rsp + L_DSTP]
        mov     rsi, [rsp + L_RING]
        mov     r11, [rsp + L_V0]
        mov     rbx, [rsp + L_V1]
        imul    r12, [rsp + L_NB], BLOCK_BYTES
        lea     r9, [r8 - 2 - LANES]          ; x of the last block
        ; ---- pointers to the five ring slots, oldest row first --------------------------------
        ; row y-2+k lives in slot (s0 + k) mod 5; a pointer that runs off the end wraps to slot 0
        mov     eax, [rsp + L_S0]
        shl     eax, SLOT_SHIFT
        lea     rbp, [rsi + rax]              ; slot of row y-2
        lea     rax, [rsi + 5 * SLOT_BYTES]   ; one past the last slot
        lea     r13, [rbp + SLOT_BYTES]       ; slot of row y-1
        cmp     r13, rax
        cmovae  r13, rsi
        lea     r14, [r13 + SLOT_BYTES]       ; slot of row y
        cmp     r14, rax
        cmovae  r14, rsi
        lea     r15, [r14 + SLOT_BYTES]       ; slot of row y+1
        cmp     r15, rax
        cmovae  r15, rsi
        lea     rcx, [r15 + SLOT_BYTES]       ; slot of row y+2
        cmp     rcx, rax
        cmovae  rcx, rsi

        ; ---- 16 output pixels per step: Gx, Gy, S from the ring, D from V0/V1 ----------------
        mov     eax, 2                        ; rax = x
        xor     r10d, r10d                    ; r10 = byte offset of the block in the ring
.cloop:
        ; |Gx| = |hx0 + hx4 + 4 (hx1 + hx3) + 6 hx2|
        vmovdqu ymm0, [rbp + r10 + T_HX]
        vmovdqu ymm1, [r13 + r10 + T_HX]
        vmovdqu ymm2, [r14 + r10 + T_HX]
        vmovdqu ymm3, [r15 + r10 + T_HX]
        vmovdqu ymm4, [rcx + r10 + T_HX]
        vpaddw  ymm0, ymm0, ymm4
        vpaddw  ymm1, ymm1, ymm3
        vpsllw  ymm1, ymm1, 2
        vpaddw  ymm0, ymm0, ymm1
        vpsllw  ymm3, ymm2, 2                 ; 4 hx2
        vpaddw  ymm2, ymm2, ymm2              ; 2 hx2
        vpaddw  ymm3, ymm3, ymm2              ; 6 hx2
        vpaddw  ymm0, ymm0, ymm3              ; Gx
        vpabsw  ymm0, ymm0
        ; |Gy| = |(hy4 - hy0) + 2 (hy3 - hy1)|
        vmovdqu ymm1, [rcx + r10 + T_HY]
        vmovdqu ymm2, [rbp + r10 + T_HY]
        vpsubw  ymm1, ymm1, ymm2
        vmovdqu ymm2, [r15 + r10 + T_HY]
        vmovdqu ymm3, [r13 + r10 + T_HY]
        vpsubw  ymm2, ymm2, ymm3
        vpaddw  ymm2, ymm2, ymm2
        vpaddw  ymm1, ymm1, ymm2              ; Gy
        vpabsw  ymm1, ymm1
        vpaddw  ymm0, ymm0, ymm1              ; |Gx| + |Gy|
        ; |S| = |(A0 - A4) + (B1 - B3)|           (middle row skipped)
        vmovdqu ymm1, [rbp + r10 + T_A]
        vmovdqu ymm2, [rcx + r10 + T_A]
        vpsubw  ymm1, ymm1, ymm2
        vmovdqu ymm2, [r13 + r10 + T_B]
        vmovdqu ymm3, [r15 + r10 + T_B]
        vpsubw  ymm2, ymm2, ymm3
        vpaddw  ymm1, ymm1, ymm2              ; S
        vpabsw  ymm1, ymm1
        ; |D| = |(V0(x-2) - V0(x+2)) + (V1(x-1) - V1(x+1))|   (middle column skipped)
        vmovdqu ymm2, [r11 + rax*2 - 4]
        vmovdqu ymm3, [r11 + rax*2 + 4]
        vpsubw  ymm2, ymm2, ymm3
        vmovdqu ymm3, [rbx + rax*2 - 2]
        vmovdqu ymm4, [rbx + rax*2 + 2]
        vpsubw  ymm3, ymm3, ymm4
        vpaddw  ymm2, ymm2, ymm3              ; D
        vpabsw  ymm2, ymm2
        ; combine: |Gx| + |Gy| + max(|S|, |D|), clamp to 255, narrow, store
        vpmaxsw ymm1, ymm1, ymm2              ; both are >= 0 and <= 17850: signed max is safe
        vpaddw  ymm0, ymm0, ymm1              ; unsigned 16-bit sum (<= 42330)
        vpminuw ymm0, ymm0, ymm11             ; clamp to 255 BEFORE the pack (unsigned min)
        vpackuswb ymm0, ymm0, ymm0
        vpermq  ymm0, ymm0, 0x08              ; pack works per 128-bit lane: bring the two halves together
        vmovdqu [rdi + rax], xmm0             ; 16 result bytes
        add     eax, LANES                    ; next block; the last one is clamped to x = w - 2 - LANES
        cmp     eax, r9d
        cmova   eax, r9d
        add     r10, BLOCK_BYTES
        cmp     r10, r12
        jb      .cloop
        jmp     .rownext

; ---- scalar part: only for rows narrower than one block, from the 25 weights ---------------
.tail:
        mov     r8, [rsp + L_W]
        mov     r10d, 2                       ; r10 = x = first interior column
        lea     r11, [r8 - 2]                 ; r11 = x_end (exclusive): interior columns x < w - 2
        mov     rbx, [rsp + L_ROWP]           ; rbx = src row y-2
        mov     rdi, [rsp + L_DSTP]           ; rdi = dst row y
.tpix:
        cmp     r10, r11
        jae     .rownext
        xor     r12d, r12d                    ; Gx
        xor     r13d, r13d                    ; Gy
        xor     r14d, r14d                    ; Gd
        xor     r15d, r15d                    ; Gdt
        lea     rsi, [rel sobel5_taps]
        lea     rbp, [rbx + r10 - 2]          ; -> pixel (x-2, y-2)
        mov     ecx, 5                        ; 5 rows
.trow:
        mov     edx, 5                        ; 5 columns
.tcol:
        movzx   eax, byte [rbp]
        movsx   r9d, byte [rsi]               ; Gx weight
        imul    r9d, eax
        add     r12d, r9d
        movsx   r9d, byte [rsi + 1]           ; Gy weight
        imul    r9d, eax
        add     r13d, r9d
        movsx   r9d, byte [rsi + 2]           ; Gd weight
        imul    r9d, eax
        add     r14d, r9d
        movsx   r9d, byte [rsi + 3]           ; Gdt weight
        imul    r9d, eax
        add     r15d, r9d
        add     rsi, 4
        inc     rbp
        dec     edx
        jnz     .tcol
        lea     rbp, [rbp + r8 - 5]           ; start of the next row
        dec     ecx
        jnz     .trow

        mov     eax, r12d                     ; |Gx|
        neg     r12d
        cmovs   r12d, eax
        mov     eax, r13d                     ; |Gy|
        neg     r13d
        cmovs   r13d, eax
        mov     eax, r14d                     ; |Gd|
        neg     r14d
        cmovs   r14d, eax
        mov     eax, r15d                     ; |Gdt|
        neg     r15d
        cmovs   r15d, eax
        add     r12d, r13d
        add     r12d, r14d
        add     r12d, r15d
        mov     eax, 255                      ; clamp to 255
        cmp     r12d, 255
        cmova   r12d, eax
        mov     [rdi + r10], r12b
        inc     r10
        jmp     .tpix

.rownext:
        mov     r8, [rsp + L_W]
        inc     qword [rsp + L_Y]
        add     [rsp + L_ROWP], r8
        add     [rsp + L_DSTP], r8
        mov     eax, [rsp + L_S0]             ; oldest slot advances: s0 = (s0 + 1) mod 5
        inc     eax
        cmp     eax, 5
        jb      .s0ok
        xor     eax, eax
.s0ok:
        mov     [rsp + L_S0], eax
        jmp     .rowloop

.done:
        vmovdqu xmm6,  [rsp + L_XMM +  0]
        vmovdqu xmm7,  [rsp + L_XMM + 16]
        vmovdqu xmm8,  [rsp + L_XMM + 32]
        vmovdqu xmm9,  [rsp + L_XMM + 48]
        vmovdqu xmm10, [rsp + L_XMM + 64]
        vmovdqu xmm11, [rsp + L_XMM + 80]
        vzeroupper                            ; leave no dirty upper YMM state behind
        add     rsp, FRAME
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rsi                           ; reverse order of the pushes
        pop     rdi
        pop     rbp
        pop     rbx
        ret

.all_zero:                                      ; width < 5 or height < 5: output is all border
        mov     rdi, rdx
        mov     rax, r8
        imul    rax, r9
        mov     rcx, rax
        xor     eax, eax
        rep stosb
        jmp     .done

; -----------------------------------------------------------------------------
; .hpass - horizontal pass of ONE input row into one ring slot
;   in:  rsi = src row   rdi = ring + slot * SLOT_BYTES   r12 = nb * BLOCK_BYTES
;        r11 = w - 2 - LANES (x of the last block, which overlaps the one before it)
;   uses rax, r10, ymm0..ymm9
; -----------------------------------------------------------------------------
.hpass:
        mov     eax, 2                        ; rax = x (first interior column)
        xor     r10d, r10d                    ; r10 = byte offset of the block
.hloop:
        vpmovzxbw ymm0, [rsi + rax - 2]       ; p0 .. p4 = pixels x-2 .. x+2, widened to int16
        vpmovzxbw ymm1, [rsi + rax - 1]
        vpmovzxbw ymm2, [rsi + rax]
        vpmovzxbw ymm3, [rsi + rax + 1]
        vpmovzxbw ymm4, [rsi + rax + 2]
        vpaddw  ymm5, ymm0, ymm4              ; e = p0 + p4
        vpaddw  ymm6, ymm1, ymm3              ; f = p1 + p3
        vpsubw  ymm7, ymm4, ymm0              ; g = p4 - p0
        vpsubw  ymm8, ymm3, ymm1              ; d = p3 - p1
        vpaddw  ymm8, ymm8, ymm8              ; 2d
        vpaddw  ymm7, ymm7, ymm8              ; hx = g + 2d                 (-1 -2 0 2 1)
        vpsllw  ymm8, ymm6, 2                 ; 4f
        vpaddw  ymm8, ymm8, ymm5              ; e + 4f
        vpsllw  ymm9, ymm2, 2                 ; 4 p2
        vpaddw  ymm8, ymm8, ymm9              ; e + 4f + 4 p2
        vpaddw  ymm9, ymm2, ymm2              ; 2 p2
        vpaddw  ymm8, ymm8, ymm9              ; hy = e + 4f + 6 p2          (1 4 6 4 1)
        vpaddw  ymm0, ymm5, ymm6              ; m = e + f
        vpsllw  ymm1, ymm0, 2                 ; 4m
        vpaddw  ymm0, ymm0, ymm0              ; 2m
        vpaddw  ymm0, ymm0, ymm1              ; 6m
        vpaddw  ymm0, ymm0, ymm9              ; 6m + 2 p2
        vpxor   ymm1, ymm1, ymm1
        vpsubw  ymm0, ymm1, ymm0              ; A = -(6m + 2 p2)            (-6 -6 -2 -6 -6)
        vpaddw  ymm5, ymm5, ymm5              ; 2e
        vpsllw  ymm3, ymm6, 3                 ; 8f
        vpsllw  ymm6, ymm6, 2                 ; 4f
        vpaddw  ymm6, ymm6, ymm3              ; 12f
        vpsllw  ymm2, ymm2, 4                 ; 16 p2
        vpaddw  ymm5, ymm5, ymm6
        vpaddw  ymm5, ymm5, ymm2              ; 2e + 12f + 16 p2
        vpsubw  ymm5, ymm1, ymm5              ; B = -(2e + 12f + 16 p2)     (-2 -12 -16 -12 -2)
        vmovdqu [rdi + r10 + T_HX], ymm7
        vmovdqu [rdi + r10 + T_HY], ymm8
        vmovdqu [rdi + r10 + T_A],  ymm0
        vmovdqu [rdi + r10 + T_B],  ymm5
        add     eax, LANES                    ; next block; the last one is clamped to x = w - 2 - LANES
        cmp     eax, r11d
        cmova   eax, r11d
        add     r10, BLOCK_BYTES
        cmp     r10, r12
        jb      .hloop
        ret

; -----------------------------------------------------------------------------
; .vpass - vertical pass (V0 = A weights, V1 = B weights, applied down the columns)
;   in:  rbx, rbp, r13, r14, r15 = src rows y-2 .. y+2   r10 = V0   r11 = V1
;        r12 = number of blocks = ceil(w / LANES)   rdx = w - LANES (the last block overlaps)
;   Every column 0 .. w-1 is computed (the D pass needs columns x-2 .. x+LANES+1 of each block).
;   uses rax, rcx, ymm0..ymm9
; -----------------------------------------------------------------------------
.vpass:
        xor     eax, eax                      ; block counter
.vloop:
        mov     rcx, rax
        shl     rcx, LANE_SHIFT               ; rcx = first column of this block
        cmp     rcx, rdx
        cmova   rcx, rdx                      ; the last block is clamped to column w - LANES
        vpmovzxbw ymm0, [rbx + rcx]
        vpmovzxbw ymm1, [rbp + rcx]
        vpmovzxbw ymm2, [r13 + rcx]
        vpmovzxbw ymm3, [r14 + rcx]
        vpmovzxbw ymm4, [r15 + rcx]
        vpaddw  ymm5, ymm0, ymm4              ; e = p0 + p4
        vpaddw  ymm6, ymm1, ymm3              ; f = p1 + p3
        vpaddw  ymm9, ymm2, ymm2              ; 2 p2
        vpaddw  ymm0, ymm5, ymm6              ; m = e + f
        vpsllw  ymm1, ymm0, 2                 ; 4m
        vpaddw  ymm0, ymm0, ymm0              ; 2m
        vpaddw  ymm0, ymm0, ymm1              ; 6m
        vpaddw  ymm0, ymm0, ymm9              ; 6m + 2 p2
        vpxor   ymm1, ymm1, ymm1
        vpsubw  ymm0, ymm1, ymm0              ; A = -(6m + 2 p2)
        vpaddw  ymm5, ymm5, ymm5              ; 2e
        vpsllw  ymm3, ymm6, 3                 ; 8f
        vpsllw  ymm6, ymm6, 2                 ; 4f
        vpaddw  ymm6, ymm6, ymm3              ; 12f
        vpsllw  ymm2, ymm2, 4                 ; 16 p2
        vpaddw  ymm5, ymm5, ymm6
        vpaddw  ymm5, ymm5, ymm2
        vpsubw  ymm5, ymm1, ymm5              ; B = -(2e + 12f + 16 p2)
        vmovdqu [r10 + rcx*2], ymm0           ; V0
        vmovdqu [r11 + rcx*2], ymm5           ; V1
        inc     rax
        cmp     rax, r12
        jb      .vloop
        ret

