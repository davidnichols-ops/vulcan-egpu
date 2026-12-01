// vulcan-qwen-kernels.h — Bare-metal GCN3 (gfx803 / Polaris) compute kernels
// for full GPU-resident 1-doorbell Qwen3-4B (Q4_0 + Q8_0) inference on RX 470 8GB.
// Every opcode is verified bit-for-bit against LLVM test/MC/AMDGPU/gfx8_asm_*.s.
#pragma once
#include <stdint.h>

#define SOP2(op, sdst, ssrc1, ssrc0) \
    ((2u << 30) | (((op) & 0x7fu) << 23) | (((sdst) & 0x7fu) << 16) | (((ssrc1) & 0xffu) << 8) | ((ssrc0) & 0xffu))
#define SOP1(op, sdst, ssrc0) \
    (0xbe800000u | (((sdst) & 0x7fu) << 16) | (((op) & 0xffu) << 8) | ((ssrc0) & 0xffu))
#define SOPC(op, ssrc1, ssrc0) \
    (0xbf000000u | (((op) & 0x7fu) << 16) | (((ssrc1) & 0xffu) << 8) | ((ssrc0) & 0xffu))
#define SOPP(op, simm16) \
    (0xbf800000u | (((op) & 0x7fu) << 16) | ((uint32_t)(uint16_t)(int16_t)(simm16)))
#define VOP2(op, vdst, vsrc1, src0) \
    ((((op) & 0x3fu) << 25) | (((vdst) & 0xffu) << 17) | (((vsrc1) & 0xffu) << 9) | ((src0) & 0x1ffu))
#define VOP1(op, vdst, src0) \
    (0x7e000000u | (((vdst) & 0xffu) << 17) | (((op) & 0xffu) << 9) | ((src0) & 0x1ffu))
#define VOPC(op, vsrc1, src0) \
    (0x7c000000u | (((op) & 0xffu) << 17) | (((vsrc1) & 0xffu) << 9) | ((src0) & 0x1ffu))

#define IMM(k)   (0x80u + (uint32_t)(k))
#define IMM_M1   0xc1u
#define VGPR(n)  (0x100u + (uint32_t)(n))
#define LIT      0xffu
#define EXEC_LO  0x7eu

// 6-step 64-lane hardware DPP reduction into lane 63 (op=0x01 add_f32, 0x0b max_f32)
static inline void emit_dpp64(uint32_t *out, int *n, uint32_t vop2_op, uint32_t vreg) {
    const uint32_t steps[6][2] = {
        { 0x111u, 0xffu }, { 0x112u, 0xffu }, { 0x114u, 0xffu },
        { 0x118u, 0xffu }, { 0x142u, 0xafu }, { 0x143u, 0xcfu },
    };
    for (int i = 0; i < 6; i++) {
        out[(*n)++] = SOPP(0x00u, 1);
        out[(*n)++] = VOP2(vop2_op, vreg, vreg, 0xfau);
        out[(*n)++] = (steps[i][1] << 24) | (steps[i][0] << 8) | vreg;
    }
}

// 4-step 16-lane hardware DPP sum reduction into lane 0 of each 16-lane row
static inline void emit_dpp16_sum(uint32_t *out, int *n, uint32_t vreg) {
    const uint32_t shifts[4] = { 8u, 4u, 2u, 1u };
    for (int s = 0; s < 4; s++) {
        out[(*n)++] = SOPP(0x00u, 1);
        out[(*n)++] = VOP2(0x01u, vreg, vreg, 0xfau);
        out[(*n)++] = (0xffu << 24) | (1u << 19) | ((0x100u | shifts[s]) << 8) | vreg;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. SH_GEMV_Q4_0: 2-Row-Reuse Coalesced 16-lane/row Q4_0 GEMV (8 rows/wavefront!)
//    Each 16-lane sub-row computes TWO adjacent output rows simultaneously,
//    halving L1 x[] traffic and doubling GDDR5 weight MLP in flight!
//    Requires rows % 2 == 0 and cols % 512 == 0 (true for all Qwen3-4B tensors!).
//    USER_SGPR=10:
//      s[0:1]=qs_ptr, s[2:3]=sc_ptr, s[4:5]=x_ptr, s[6:7]=y_ptr, s8=rows, s9=nb (cols/32)
//      s10 = tgid_x (launch groups_x = (rows + 7) / 8)
//    VGPRs=44 (10), SGPRs=24 (2).
// ─────────────────────────────────────────────────────────────────────────────
static int build_gemv_q4_0_shader(uint32_t *out) {
    int n = 0;
    // row0 = (tgid_x << 3) + ((v0 >> 4) << 1)
    out[n++] = SOP2(0x1cu, 11, IMM(3), 10);             // s11 = tgid_x * 8
    out[n++] = VOP2(0x10u, 1, 0, IMM(4));               // v1 = v0 >> 4 (0..3)
    out[n++] = VOP2(0x12u, 1, 1, IMM(1));               // v1 = 0,2,4,6
    out[n++] = VOP2(0x19u, 1, 1, 11);                   // v1 = row0
    out[n++] = VOPC(0xdcu, 1, 8);                       // EXEC = (rows > row0)
    int br_done = n++;

    out[n++] = VOP2(0x13u, 2, 0, IMM(15));              // v2 = lane (0..15)
    // block_idx0 = row0 * nb + lane
    out[n++] = VOP2(0x08u, 3, 1, 9);                    // v3 = row0 * nb
    out[n++] = VOP2(0x19u, 3, 3, VGPR(2));              // v3 = block_idx0

    // s13 = nb * 16 (row qs byte stride), s14 = nb * 2 (row sc byte stride)
    out[n++] = SOP2(0x1cu, 13, IMM(4), 9);
    out[n++] = SOP2(0x1cu, 14, IMM(1), 9);

    // qs0_cur in v[6:7], qs1_cur in v[34:35] = qs0_cur + nb*16
    out[n++] = VOP2(0x12u, 4, 3, IMM(4));
    out[n++] = VOP2(0x19u, 6, 4, 0);
    out[n++] = VOP1(0x01u, 7, 1);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 34, 6, 13);
    out[n++] = VOP1(0x01u, 35, VGPR(7));
    out[n++] = VOP2(0x1cu, 35, 35, IMM(0));

    // sc0_cur in v[8:9], sc1_cur in v[36:37] = sc0_cur + nb*2
    out[n++] = VOP2(0x12u, 4, 3, IMM(1));
    out[n++] = VOP2(0x19u, 8, 4, 2);
    out[n++] = VOP1(0x01u, 9, 3);
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 36, 8, 14);
    out[n++] = VOP1(0x01u, 37, VGPR(9));
    out[n++] = VOP2(0x1cu, 37, 37, IMM(0));

    // x_cur in v[10:11] = x_ptr + lane * 128
    out[n++] = VOP2(0x12u, 4, 2, IMM(7));
    out[n++] = VOP2(0x19u, 10, 4, 4);
    out[n++] = VOP1(0x01u, 11, 5);
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));

    out[n++] = VOP1(0x01u, 3, IMM(0));                  // v3 = acc0 = 0.0f
    out[n++] = VOP1(0x01u, 4, IMM(0));                  // v4 = acc1 = 0.0f
    out[n++] = SOP2(0x1eu, 12, IMM(4), 9);              // s12 = nb / 16

    int loop_idx = n;
    // Issue ALL 4 weight loads (row0 qs+sc, row1 qs+sc) concurrently!
    out[n++] = 0xdc5c0000u; out[n++] = (12u << 24) | 6u;  // qs0 -> v[12:15]
    out[n++] = 0xdc480000u; out[n++] = (16u << 24) | 8u;  // d0  -> v16
    out[n++] = 0xdc5c0000u; out[n++] = (26u << 24) | 34u; // qs1 -> v[26:29]
    out[n++] = 0xdc480000u; out[n++] = (30u << 24) | 36u; // d1  -> v30

    out[n++] = VOP1(0x01u, 38, VGPR(10));               // x_lo_scan
    out[n++] = VOP1(0x01u, 39, VGPR(11));
    out[n++] = VOP2(0x19u, 40, 10, IMM(64));            // x_hi_scan = x_cur + 64
    out[n++] = VOP1(0x01u, 41, VGPR(11));
    out[n++] = VOP2(0x1cu, 41, 41, IMM(0));

    out[n++] = VOP1(0x01u, 31, IMM(0));                 // v31 = sum_x (shared!)
    out[n++] = VOP1(0x01u, 32, IMM(0));                 // v32 = dot0
    out[n++] = VOP1(0x01u, 33, IMM(0));                 // v33 = dot1

    for (int dw = 0; dw < 4; dw++) {
        uint32_t q0 = 12u + (uint32_t)dw;
        uint32_t q1 = 26u + (uint32_t)dw;
        out[n++] = 0xdc5c0000u; out[n++] = (18u << 24) | 38u; // x_lo[0..3] -> v[18:21]
        out[n++] = 0xdc5c0000u; out[n++] = (22u << 24) | 40u; // x_hi[0..3] -> v[22:25]
        out[n++] = SOPP(0x0cu, 0);
        if (dw == 0) {
            out[n++] = VOP1(0x0bu, 16, VGPR(16));       // d0 f16->f32
            out[n++] = VOP1(0x0bu, 30, VGPR(30));       // d1 f16->f32
        }
        for (int b = 0; b < 4; b++) {
            uint32_t xlo = 18u + (uint32_t)b;
            uint32_t xhi = 22u + (uint32_t)b;
            // Shared sum_x
            out[n++] = VOP2(0x01u, 31, 31, VGPR(xlo));
            out[n++] = VOP2(0x01u, 31, 31, VGPR(xhi));
            // Row 0 lo & hi
            out[n++] = VOP2(0x13u, 17, q0, IMM(15));
            out[n++] = VOP1(0x06u, 17, VGPR(17));
            out[n++] = VOP2(0x16u, 32, xlo, VGPR(17));
            out[n++] = VOP2(0x10u, q0, q0, IMM(4));
            out[n++] = VOP2(0x13u, 17, q0, IMM(15));
            out[n++] = VOP1(0x06u, 17, VGPR(17));
            out[n++] = VOP2(0x16u, 32, xhi, VGPR(17));
            // Row 1 lo & hi (reusing xlo & xhi!)
            out[n++] = VOP2(0x13u, 17, q1, IMM(15));
            out[n++] = VOP1(0x06u, 17, VGPR(17));
            out[n++] = VOP2(0x16u, 33, xlo, VGPR(17));
            out[n++] = VOP2(0x10u, q1, q1, IMM(4));
            out[n++] = VOP2(0x13u, 17, q1, IMM(15));
            out[n++] = VOP1(0x06u, 17, VGPR(17));
            out[n++] = VOP2(0x16u, 33, xhi, VGPR(17));
            if (b < 3) {
                out[n++] = VOP2(0x10u, q0, q0, IMM(4));
                out[n++] = VOP2(0x10u, q1, q1, IMM(4));
            }
        }
        if (dw < 3) {
            out[n++] = VOP2(0x19u, 38, 38, IMM(16));
            out[n++] = VOP2(0x1cu, 39, 39, IMM(0));
            out[n++] = VOP2(0x19u, 40, 40, IMM(16));
            out[n++] = VOP2(0x1cu, 41, 41, IMM(0));
        }
    }

    // dot0 -= 8*sum_x; acc0 += d0*dot0; dot1 -= 8*sum_x; acc1 += d1*dot1
    out[n++] = VOP2(0x16u, 32, 31, LIT); out[n++] = 0xc1000000u;
    out[n++] = VOP2(0x16u, 3, 32, VGPR(16));
    out[n++] = VOP2(0x16u, 33, 31, LIT); out[n++] = 0xc1000000u;
    out[n++] = VOP2(0x16u, 4, 33, VGPR(30));

    // Advance pointers
    out[n++] = VOP2(0x19u, 6, 6, LIT); out[n++] = 256u;
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 34, 34, LIT); out[n++] = 256u;
    out[n++] = VOP2(0x1cu, 35, 35, IMM(0));
    out[n++] = VOP2(0x19u, 8, 8, IMM(32));
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 36, 36, IMM(32));
    out[n++] = VOP2(0x1cu, 37, 37, IMM(0));
    out[n++] = VOP2(0x19u, 10, 10, LIT); out[n++] = 2048u;
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));

    out[n++] = SOP2(0x01u, 12, IMM(1), 12);
    out[n++] = SOPC(0x08u, IMM(0), 12);
    int br_loop = n++;
    out[br_loop] = SOPP(0x05u, loop_idx - (br_loop + 1));

    // Reduce BOTH acc0 (v3) and acc1 (v4) via 4-step DPP!
    emit_dpp16_sum(out, &n, 3);
    emit_dpp16_sum(out, &n, 4);

    out[n++] = VOPC(0xdau, 2, IMM(0));                  // lane == 0
    out[n++] = VOP2(0x12u, 18, 1, IMM(2));              // row0 * 4
    out[n++] = VOP2(0x19u, 18, 18, 6);                  // y_ptr + row0 * 4
    out[n++] = VOP1(0x01u, 19, 7);
    out[n++] = VOP2(0x1cu, 19, 19, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (3u << 8) | 18u; // store y[row0]
    out[n++] = VOP2(0x19u, 18, 18, IMM(4));             // +4 bytes -> row0 + 1
    out[n++] = VOP2(0x1cu, 19, 19, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (4u << 8) | 18u; // store y[row0 + 1]
    out[n++] = SOPP(0x0cu, 0);

    int done = n;
    out[br_done] = SOPP(0x08u, done - (br_done + 1));
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. SH_GEMV_Q8_0: 2-Row-Reuse Coalesced 16-lane/row Q8_0 GEMV (8 rows/wavefront!)
//    SoA layout (unsigned bias +128 applied at upload so val = (q_u8 - 128) * d):
//      qs_ptr: [rows, nb, 32 bytes] (32-byte aligned!)
//      sc_ptr: [rows, nb, 2 bytes]  (FP16 scale d per 32-weight block)
//    USER_SGPR=10: s[0:1]=qs_ptr, s[2:3]=sc_ptr, s[4:5]=x_ptr, s[6:7]=y_ptr, s8=rows, s9=nb, s10=tgid_x
//    VGPRs=44 (10), SGPRs=24 (2). Launch groups_x = (rows + 7) / 8.
// ─────────────────────────────────────────────────────────────────────────────
static int build_gemv_q8_0_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x1cu, 11, IMM(3), 10);
    out[n++] = VOP2(0x10u, 1, 0, IMM(4));
    out[n++] = VOP2(0x12u, 1, 1, IMM(1));
    out[n++] = VOP2(0x19u, 1, 1, 11);
    out[n++] = VOPC(0xdcu, 1, 8);
    int br_done = n++;

    out[n++] = VOP2(0x13u, 2, 0, IMM(15));              // lane
    out[n++] = VOP2(0x08u, 3, 1, 9);                    // row0 * nb
    out[n++] = VOP2(0x19u, 3, 3, VGPR(2));              // block_idx0

    out[n++] = SOP2(0x1cu, 13, IMM(5), 9);              // s13 = nb * 32 (row qs stride)
    out[n++] = SOP2(0x1cu, 14, IMM(1), 9);              // s14 = nb * 2  (row sc stride)

    // qs0_cur v[6:7], qs1_cur v[34:35]
    out[n++] = VOP2(0x12u, 4, 3, IMM(5));
    out[n++] = VOP2(0x19u, 6, 4, 0);
    out[n++] = VOP1(0x01u, 7, 1);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 34, 6, 13);
    out[n++] = VOP1(0x01u, 35, VGPR(7));
    out[n++] = VOP2(0x1cu, 35, 35, IMM(0));

    // sc0_cur v[8:9], sc1_cur v[36:37]
    out[n++] = VOP2(0x12u, 4, 3, IMM(1));
    out[n++] = VOP2(0x19u, 8, 4, 2);
    out[n++] = VOP1(0x01u, 9, 3);
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 36, 8, 14);
    out[n++] = VOP1(0x01u, 37, VGPR(9));
    out[n++] = VOP2(0x1cu, 37, 37, IMM(0));

    // x_cur v[10:11] = x_ptr + lane * 128
    out[n++] = VOP2(0x12u, 4, 2, IMM(7));
    out[n++] = VOP2(0x19u, 10, 4, 4);
    out[n++] = VOP1(0x01u, 11, 5);
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));

    out[n++] = VOP1(0x01u, 3, IMM(0));                  // acc0
    out[n++] = VOP1(0x01u, 4, IMM(0));                  // acc1
    out[n++] = SOP2(0x1eu, 12, IMM(4), 9);              // nb / 16

    int loop_idx = n;
    out[n++] = 0xdc480000u; out[n++] = (16u << 24) | 8u;  // d0 -> v16
    out[n++] = 0xdc480000u; out[n++] = (30u << 24) | 36u; // d1 -> v30
    out[n++] = VOP1(0x01u, 38, VGPR(10));               // x_scan
    out[n++] = VOP1(0x01u, 39, VGPR(11));
    out[n++] = VOP1(0x01u, 22, VGPR(6));                // q0_scan
    out[n++] = VOP1(0x01u, 23, VGPR(7));
    out[n++] = VOP1(0x01u, 24, VGPR(34));               // q1_scan
    out[n++] = VOP1(0x01u, 25, VGPR(35));
    out[n++] = VOP1(0x01u, 31, IMM(0));                 // sum_x
    out[n++] = VOP1(0x01u, 32, IMM(0));                 // dot0
    out[n++] = VOP1(0x01u, 33, IMM(0));                 // dot1

    for (int half = 0; half < 2; half++) {
        out[n++] = 0xdc5c0000u; out[n++] = (12u << 24) | 22u; // q0[0..3] -> v[12:15]
        out[n++] = 0xdc5c0000u; out[n++] = (26u << 24) | 24u; // q1[0..3] -> v[26:29]
        for (int dw = 0; dw < 4; dw++) {
            uint32_t q0 = 12u + (uint32_t)dw;
            uint32_t q1 = 26u + (uint32_t)dw;
            out[n++] = 0xdc5c0000u; out[n++] = (18u << 24) | 38u; // x[0..3] -> v[18:21]
            out[n++] = SOPP(0x0cu, 0);
            if (half == 0 && dw == 0) {
                out[n++] = VOP1(0x0bu, 16, VGPR(16));
                out[n++] = VOP1(0x0bu, 30, VGPR(30));
            }
            for (int b = 0; b < 4; b++) {
                uint32_t xr = 18u + (uint32_t)b;
                out[n++] = VOP2(0x01u, 31, 31, VGPR(xr));
                out[n++] = VOP2(0x13u, 17, q0, LIT); out[n++] = 0xffu;
                out[n++] = VOP1(0x06u, 17, VGPR(17));
                out[n++] = VOP2(0x16u, 32, xr, VGPR(17));
                out[n++] = VOP2(0x13u, 17, q1, LIT); out[n++] = 0xffu;
                out[n++] = VOP1(0x06u, 17, VGPR(17));
                out[n++] = VOP2(0x16u, 33, xr, VGPR(17));
                if (b < 3) {
                    out[n++] = VOP2(0x10u, q0, q0, IMM(8));
                    out[n++] = VOP2(0x10u, q1, q1, IMM(8));
                }
            }
            if (!(half == 1 && dw == 3)) {
                out[n++] = VOP2(0x19u, 38, 38, IMM(16));
                out[n++] = VOP2(0x1cu, 39, 39, IMM(0));
            }
        }
        if (half == 0) {
            out[n++] = VOP2(0x19u, 22, 22, IMM(16));
            out[n++] = VOP2(0x1cu, 23, 23, IMM(0));
            out[n++] = VOP2(0x19u, 24, 24, IMM(16));
            out[n++] = VOP2(0x1cu, 25, 25, IMM(0));
        }
    }

    out[n++] = VOP2(0x16u, 32, 31, LIT); out[n++] = 0xc3000000u;
    out[n++] = VOP2(0x16u, 3, 32, VGPR(16));
    out[n++] = VOP2(0x16u, 33, 31, LIT); out[n++] = 0xc3000000u;
    out[n++] = VOP2(0x16u, 4, 33, VGPR(30));

    out[n++] = VOP2(0x19u, 6, 6, LIT); out[n++] = 512u;
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 34, 34, LIT); out[n++] = 512u;
    out[n++] = VOP2(0x1cu, 35, 35, IMM(0));
    out[n++] = VOP2(0x19u, 8, 8, IMM(32));
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 36, 36, IMM(32));
    out[n++] = VOP2(0x1cu, 37, 37, IMM(0));
    out[n++] = VOP2(0x19u, 10, 10, LIT); out[n++] = 2048u;
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));

    out[n++] = SOP2(0x01u, 12, IMM(1), 12);
    out[n++] = SOPC(0x08u, IMM(0), 12);
    int br_loop = n++;
    out[br_loop] = SOPP(0x05u, loop_idx - (br_loop + 1));

    emit_dpp16_sum(out, &n, 3);
    emit_dpp16_sum(out, &n, 4);
    out[n++] = VOPC(0xdau, 2, IMM(0));
    out[n++] = VOP2(0x12u, 18, 1, IMM(2));
    out[n++] = VOP2(0x19u, 18, 18, 6);
    out[n++] = VOP1(0x01u, 19, 7);
    out[n++] = VOP2(0x1cu, 19, 19, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (3u << 8) | 18u;
    out[n++] = VOP2(0x19u, 18, 18, IMM(4));
    out[n++] = VOP2(0x1cu, 19, 19, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (4u << 8) | 18u;
    out[n++] = SOPP(0x0cu, 0);

    int done = n;
    out[br_done] = SOPP(0x08u, done - (br_done + 1));
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. SH_EMBED_Q8_0: Dequantize 1 row of Q8_0 SoA embedding table -> dst[0..dim-1]
//    USER_SGPR=8: s[0:1]=row_qs, s[2:3]=row_sc, s[4:5]=dst, s6=dim, s7=0, s8=tgid_x
//    VGPRs=12 (2), SGPRs=16 (1). Launch groups_x = (dim + 63) / 64.
// ─────────────────────────────────────────────────────────────────────────────
static int build_embed_q8_0_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x1cu, 9, IMM(6), 8);               // tgid_x << 6
    out[n++] = VOP2(0x19u, 1, 0, 9);                    // v1 = idx (0..dim-1)
    out[n++] = VOPC(0xdcu, 1, 6);                       // EXEC = (dim > idx)
    int br_done = n++;

    // blk = idx >> 5; sc_off = blk * 2; byte_word_off = idx & ~3; byte_shift = (idx & 3) * 8
    out[n++] = VOP2(0x10u, 2, 1, IMM(5));               // blk = idx >> 5
    out[n++] = VOP2(0x12u, 2, 2, IMM(1));               // sc_off = blk * 2
    out[n++] = VOP2(0x19u, 3, 2, 2);                    // v[3:4] = row_sc + sc_off
    out[n++] = VOP1(0x01u, 4, 3);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc480000u; out[n++] = (5u << 24) | 3u; // flat_load_ushort d_f16 -> v5

    // Load 4-byte aligned word from row_qs + (idx & ~3), extract byte (idx & 3)
    out[n++] = VOP2(0x10u, 6, 1, IMM(2));               // idx >> 2
    out[n++] = VOP2(0x12u, 6, 6, IMM(2));               // (idx & ~3)
    out[n++] = VOP2(0x19u, 7, 6, 0);                    // v[7:8] = row_qs + (idx & ~3)
    out[n++] = VOP1(0x01u, 8, 1);
    out[n++] = VOP2(0x1cu, 8, 8, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (9u << 24) | 7u; // flat_load_dword -> v9
    out[n++] = SOPP(0x0cu, 0);

    out[n++] = VOP1(0x0bu, 5, VGPR(5));                 // d = v_cvt_f32_f16
    out[n++] = VOP2(0x13u, 6, 1, IMM(3));               // idx & 3
    out[n++] = VOP2(0x12u, 6, 6, IMM(3));               // (idx & 3) * 8
    out[n++] = VOP2(0x10u, 9, 9, VGPR(6));              // v9 >>= shift
    out[n++] = VOP2(0x13u, 9, 9, LIT); out[n++] = 0xffu;// q_u8 = v9 & 0xff
    out[n++] = VOP1(0x06u, 9, VGPR(9));                 // float(q_u8)
    out[n++] = VOP2(0x01u, 9, 9, LIT); out[n++] = 0xc3000000u; // - 128.0f
    out[n++] = VOP2(0x05u, 9, 9, VGPR(5));              // * d

    out[n++] = VOP2(0x12u, 2, 1, IMM(2));               // idx * 4
    out[n++] = VOP2(0x19u, 3, 2, 4);                    // v[3:4] = dst + idx*4
    out[n++] = VOP1(0x01u, 4, 5);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (9u << 8) | 3u;  // store dst[idx] glc
    out[n++] = SOPP(0x0cu, 0);

    int done = n;
    out[br_done] = SOPP(0x08u, done - (br_done + 1));
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. SH_RMSNORM_HEAD: General RMSNorm supporting BOTH full vector (groups_x=1)
//    AND per-head Q/K RMSNorm (groups_x=32 or 8, each head offset = tgid_x*dim*4)!
//    USER_SGPR=10: s[0:1]=x_base, s[2:3]=w, s[4:5]=o_base, s6=dim, s7=inv_dim_f32, s8=eps_f32, s9=0, s10=tgid_x
//    VGPRs=16 (3), SGPRs=24 (2).
// ─────────────────────────────────────────────────────────────────────────────
static int build_rmsnorm_head_shader(uint32_t *out) {
    int n = 0;
    // head_byte_off = tgid_x * dim * 4 -> add to x_base (v[12:13]) and o_base (v[14:15])
    out[n++] = SOP2(0x24u, 11, 6, 10);                  // s11 = tgid_x * dim
    out[n++] = SOP2(0x1cu, 11, IMM(2), 11);             // s11 = tgid_x * dim * 4
    out[n++] = VOP1(0x01u, 2, 11);
    out[n++] = VOP2(0x19u, 12, 2, 0);                   // v[12:13] = x_head
    out[n++] = VOP1(0x01u, 13, 1);
    out[n++] = VOP2(0x1cu, 13, 13, IMM(0));
    out[n++] = VOP2(0x19u, 14, 2, 4);                   // v[14:15] = o_head
    out[n++] = VOP1(0x01u, 15, 5);
    out[n++] = VOP2(0x1cu, 15, 15, IMM(0));

    // Phase 1: ss = sum(x[i]^2)
    out[n++] = VOP1(0x01u, 5, IMM(0));
    out[n++] = VOP1(0x01u, 1, VGPR(0));
    out[n++] = SOP1(0x00u, 12, IMM(0));
    int l1 = n;
    out[n++] = SOP1(0x01u, 14, EXEC_LO);
    out[n++] = VOPC(0xdcu, 1, 6);
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 12, VGPR(2));
    out[n++] = VOP1(0x01u, 4, VGPR(13));
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (6u << 24) | 3u;
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x16u, 5, 6, VGPR(6));
    out[n++] = SOP1(0x01u, EXEC_LO, 14);
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 12, IMM(64), 12);
    out[n++] = SOPC(0x0au, 6, 12);
    int br1 = n++;
    out[br1] = SOPP(0x05u, l1 - (br1 + 1));

    // Phase 2: 64-lane DPP sum -> lane 63 -> rsq -> s13
    emit_dpp64(out, &n, 0x01u, 5);
    out[n++] = VOPC(0xdau, 0, IMM(63));
    out[n++] = VOP2(0x05u, 5, 5, 7);                    // ss * inv_dim
    out[n++] = VOP2(0x01u, 5, 5, 8);                    // + eps (s8!)
    out[n++] = VOP1(0x24u, 5, VGPR(5));                 // rsq
    out[n++] = VOP1(0x02u, 13, VGPR(5));                // s13 = scale
    out[n++] = SOP1(0x01u, EXEC_LO, IMM_M1);

    // Phase 3: o_head[i] = w[i] * (s13 * x_head[i])
    out[n++] = VOP1(0x01u, 1, VGPR(0));
    out[n++] = SOP1(0x00u, 12, IMM(0));
    int l2 = n;
    out[n++] = VOPC(0xdcu, 1, 6);
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 12, VGPR(2));
    out[n++] = VOP1(0x01u, 4, VGPR(13));
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = VOP2(0x19u, 8, 2, 2);                    // w + v2
    out[n++] = VOP1(0x01u, 9, 3);
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (6u << 24) | 3u;
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 8u;
    out[n++] = VOP2(0x19u, 10, 14, VGPR(2));            // o_head + v2
    out[n++] = VOP1(0x01u, 11, VGPR(15));
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x05u, 6, 6, 13);
    out[n++] = VOP2(0x05u, 6, 6, VGPR(7));
    out[n++] = 0xdc710000u; out[n++] = (6u << 8) | 10u; // store glc (safe even if o==x in-place!)
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 12, IMM(64), 12);
    out[n++] = SOPC(0x0au, 6, 12);
    int br2 = n++;
    out[br2] = SOPP(0x05u, l2 - (br2 + 1));
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. SH_ADD_RMSNORM: Fused x[i] += y[i]; o[i] = w[i] * x[i] / sqrt(mean(x^2) + eps)
//    USER_SGPR=12: s[0:1]=x, s[2:3]=y, s[4:5]=w, s[6:7]=o, s8=dim, s9=inv_dim, s10=eps_f32, s11=0
//    VGPRs=16 (3), SGPRs=24 (2). Launch groups_x = 1.
// ─────────────────────────────────────────────────────────────────────────────
static int build_qwen_add_rmsnorm_shader(uint32_t *out) {
    int n = 0;
    out[n++] = VOP1(0x01u, 5, IMM(0));
    out[n++] = VOP1(0x01u, 1, VGPR(0));
    out[n++] = SOP1(0x00u, 12, IMM(0));
    int l1 = n;
    out[n++] = SOP1(0x01u, 14, EXEC_LO);
    out[n++] = VOPC(0xdcu, 1, 8);
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 2, 0);
    out[n++] = VOP1(0x01u, 4, 1);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = VOP2(0x19u, 8, 2, 2);
    out[n++] = VOP1(0x01u, 9, 3);
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (6u << 24) | 3u;
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 8u;
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x01u, 6, 6, VGPR(7));
    out[n++] = 0xdc710000u; out[n++] = (6u << 8) | 3u;
    out[n++] = VOP2(0x16u, 5, 6, VGPR(6));
    out[n++] = SOP1(0x01u, EXEC_LO, 14);
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 12, IMM(64), 12);
    out[n++] = SOPC(0x0au, 8, 12);
    int br1 = n++;
    out[br1] = SOPP(0x05u, l1 - (br1 + 1));
    out[n++] = SOPP(0x0cu, 0);

    emit_dpp64(out, &n, 0x01u, 5);
    out[n++] = VOPC(0xdau, 0, IMM(63));
    out[n++] = VOP2(0x05u, 5, 5, 9);
    out[n++] = VOP2(0x01u, 5, 5, 10);                   // + eps (s10!)
    out[n++] = VOP1(0x24u, 5, VGPR(5));
    out[n++] = VOP1(0x02u, 13, VGPR(5));
    out[n++] = SOP1(0x01u, EXEC_LO, IMM_M1);

    out[n++] = VOP1(0x01u, 1, VGPR(0));
    out[n++] = SOP1(0x00u, 12, IMM(0));
    int l2 = n;
    out[n++] = VOPC(0xdcu, 1, 8);
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 2, 0);
    out[n++] = VOP1(0x01u, 4, 1);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = VOP2(0x19u, 8, 2, 4);
    out[n++] = VOP1(0x01u, 9, 5);
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = 0xdc510000u; out[n++] = (6u << 24) | 3u;
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 8u;
    out[n++] = VOP2(0x19u, 10, 2, 6);
    out[n++] = VOP1(0x01u, 11, 7);
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x05u, 6, 6, 13);
    out[n++] = VOP2(0x05u, 6, 6, VGPR(7));
    out[n++] = 0xdc710000u; out[n++] = (6u << 8) | 10u;
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 12, IMM(64), 12);
    out[n++] = SOPC(0x0au, 8, 12);
    int br2 = n++;
    out[br2] = SOPP(0x05u, l2 - (br2 + 1));
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 6. SH_ROPE_NEOX: Qwen3 half-split RoPE for head_dim=128 (64 lanes = 64 pairs!)
//    Each wavefront handles 1 head h = tgid_x: pairs (d, d+64) for d=tid (0..63)!
//    cs_pos layout: [cos[0..63], sin[0..63]] (64 cos floats followed by 64 sin floats = 512 B/pos!)
//    USER_SGPR=6: s[0:1]=vec_base (Q or K), s[2:3]=cs_pos, s4=0, s5=0, s6=tgid_x
//    VGPRs=16 (3), SGPRs=16 (1). Launch groups_x = n_heads (32 for Q, 8 for K).
// ─────────────────────────────────────────────────────────────────────────────
static int build_rope_neox128_shader(uint32_t *out) {
    int n = 0;
    // head_off = tgid_x * 512 (128 * 4 bytes); lane_off = v0 * 4
    out[n++] = SOP2(0x1cu, 7, IMM(9), 6);               // s7 = tgid_x << 9 (= tgid_x * 512)
    out[n++] = VOP2(0x12u, 1, 0, IMM(2));               // v1 = d * 4 (0..252)
    // cos from cs_pos + v1; sin from cs_pos + v1 + 256
    out[n++] = VOP2(0x19u, 2, 1, 2);
    out[n++] = VOP1(0x01u, 3, 3);
    out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (6u << 24) | 2u; // cos -> v6
    out[n++] = VOP2(0x19u, 2, 2, LIT); out[n++] = 256u;
    out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 2u; // sin -> v7

    // x0 addr in v[10:11] = vec_base + s7 + v1; x1 addr in v[12:13] = x0 + 256
    out[n++] = VOP2(0x19u, 4, 1, 7);                    // v4 = s7 + v1
    out[n++] = VOP2(0x19u, 10, 4, 0);
    out[n++] = VOP1(0x01u, 11, 1);
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (8u << 24) | 10u;// x0 -> v8
    out[n++] = VOP2(0x19u, 12, 10, LIT); out[n++] = 256u;
    out[n++] = VOP1(0x01u, 13, VGPR(11));
    out[n++] = VOP2(0x1cu, 13, 13, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (9u << 24) | 12u;// x1 -> v9
    out[n++] = SOPP(0x0cu, 0);

    // nx0 = x0*cos - x1*sin (v14); nx1 = x0*sin + x1*cos (v15)
    out[n++] = VOP2(0x05u, 14, 8, VGPR(6));
    out[n++] = VOP2(0x05u, 15, 9, VGPR(7));
    out[n++] = VOP2(0x02u, 14, 15, VGPR(14));
    out[n++] = VOP2(0x05u, 15, 8, VGPR(7));
    out[n++] = VOP2(0x16u, 15, 9, VGPR(6));
    out[n++] = 0xdc710000u; out[n++] = (14u << 8) | 10u;
    out[n++] = 0xdc710000u; out[n++] = (15u << 8) | 12u;
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 7. SH_SWIGLU: hb[i] = (hb[i] / (1 + exp(-hb[i]))) * hb2[i]
//    USER_SGPR=6: s[0:1]=hb, s[2:3]=hb2, s4=count, s5=0, s6=tgid_x
//    VGPRs=12 (2), SGPRs=16 (1). Launch groups_x = (count + 63) / 64.
// ─────────────────────────────────────────────────────────────────────────────
static int build_qwen_swiglu_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x1cu, 7, IMM(6), 6);
    out[n++] = VOP2(0x19u, 1, 0, 7);
    out[n++] = VOPC(0xdcu, 1, 4);
    int br_done = n++;
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 2, 0);
    out[n++] = VOP1(0x01u, 4, 1);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = VOP2(0x19u, 5, 2, 2);
    out[n++] = VOP1(0x01u, 6, 3);
    out[n++] = VOP2(0x1cu, 6, 6, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 3u;
    out[n++] = 0xdc500000u; out[n++] = (8u << 24) | 5u;
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x05u, 9, 7, LIT); out[n++] = 0xbfb8aa3bu;
    out[n++] = VOP1(0x20u, 9, VGPR(9));
    out[n++] = VOP2(0x01u, 9, 9, LIT); out[n++] = 0x3f800000u;
    out[n++] = VOP1(0x22u, 9, VGPR(9));
    out[n++] = VOP2(0x05u, 7, 7, VGPR(9));
    out[n++] = VOP2(0x05u, 7, 7, VGPR(8));
    out[n++] = 0xdc710000u; out[n++] = (7u << 8) | 3u;
    out[n++] = SOPP(0x0cu, 0);
    int done = n;
    out[br_done] = SOPP(0x08u, done - (br_done + 1));
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 8. SH_ATTN_GQA: 4:1 GQA Multi-Head Attention (Qwen3-4B: 32 Q heads, 8 KV heads,
//    head_dim=128, kv_dim=1024, att stride=4096 B/head = up to 1024 context!)
//    USER_SGPR=14:
//      s[0:1]=q_base, s[2:3]=kc_layer, s[4:5]=vc_layer, s[6:7]=xb_base,
//      s[8:9]=att_base, s10=n_pos (pos+1), s11=head_size (128), s12=kv_dim (1024),
//      s13=inv_sqrt_hs_f32, s14=tgid_x (=h, 0..31)
//    VGPRs=28 (6), SGPRs=32 (3). Launch groups_x = 32.
// ─────────────────────────────────────────────────────────────────────────────
static int build_attn_gqa4_shader(uint32_t *out) {
    int n = 0;
    // s15 = h * head_size * 4 (Q and xb byte offset)
    // s24 = (h >> 2) * head_size * 4 (KV head byte offset for 4:1 GQA!)
    // s16 = h * 4096 (att_head byte offset, up to 1024 tokens!)
    // s17 = kv_dim * 4 (byte stride per token t in k/v cache)
    out[n++] = SOP2(0x24u, 15, 11, 14);
    out[n++] = SOP2(0x1cu, 15, IMM(2), 15);
    out[n++] = SOP2(0x1eu, 24, IMM(2), 14);             // s24 = h >> 2 (4:1 GQA!)
    out[n++] = SOP2(0x24u, 24, 11, 24);
    out[n++] = SOP2(0x1cu, 24, IMM(2), 24);
    out[n++] = SOP2(0x1cu, 16, IMM(12), 14);            // s16 = h * 4096
    out[n++] = SOP2(0x1cu, 17, IMM(2), 12);             // s17 = kv_dim * 4

    // v[16:17]=q_head, v[18:19]=att_head, v[20:21]=k_head0, v[22:23]=v_head0
    out[n++] = VOP1(0x01u, 1, 15);
    out[n++] = VOP2(0x19u, 16, 1, 0);
    out[n++] = VOP1(0x01u, 17, 1);
    out[n++] = VOP2(0x1cu, 17, 17, IMM(0));

    out[n++] = VOP1(0x01u, 2, 16);
    out[n++] = VOP2(0x19u, 18, 2, 8);
    out[n++] = VOP1(0x01u, 19, 9);
    out[n++] = VOP2(0x1cu, 19, 19, IMM(0));

    out[n++] = VOP1(0x01u, 1, 24);                      // KV head byte offset!
    out[n++] = VOP2(0x19u, 20, 1, 2);
    out[n++] = VOP1(0x01u, 21, 3);
    out[n++] = VOP2(0x1cu, 21, 21, IMM(0));

    out[n++] = VOP2(0x19u, 22, 1, 4);
    out[n++] = VOP1(0x01u, 23, 5);
    out[n++] = VOP2(0x1cu, 23, 23, IMM(0));

    // Phase A: 4x vectorized Q.K^T + track max in v5
    out[n++] = VOP1(0x01u, 5, LIT); out[n++] = 0xff7fffffu;
    out[n++] = VOP1(0x01u, 1, VGPR(0));
    out[n++] = SOP1(0x00u, 18, IMM(0));
    int la_outer = n;
    out[n++] = SOP1(0x01u, 20, EXEC_LO);
    out[n++] = VOPC(0xdcu, 1, 10);
    out[n++] = VOP2(0x08u, 2, 1, 17);
    out[n++] = VOP2(0x19u, 6, 20, VGPR(2));
    out[n++] = VOP1(0x01u, 7, VGPR(21));
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP1(0x01u, 8, VGPR(16));
    out[n++] = VOP1(0x01u, 9, VGPR(17));
    out[n++] = VOP1(0x01u, 10, IMM(0));
    out[n++] = SOP1(0x00u, 19, 11);
    int la_inner = n;
    out[n++] = 0xdc5c0000u; out[n++] = (11u << 24) | 8u;
    out[n++] = 0xdc5c0000u; out[n++] = (24u << 24) | 6u;
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x16u, 10, 24, VGPR(11));
    out[n++] = VOP2(0x16u, 10, 25, VGPR(12));
    out[n++] = VOP2(0x16u, 10, 26, VGPR(13));
    out[n++] = VOP2(0x16u, 10, 27, VGPR(14));
    out[n++] = VOP2(0x19u, 8, 8, IMM(16));
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 6, 6, IMM(16));
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = SOP2(0x01u, 19, IMM(4), 19);
    out[n++] = SOPC(0x08u, IMM(0), 19);
    int br_ai = n++;
    out[br_ai] = SOPP(0x05u, la_inner - (br_ai + 1));

    out[n++] = VOP2(0x05u, 10, 10, 13);
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 18, VGPR(2));
    out[n++] = VOP1(0x01u, 4, VGPR(19));
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (10u << 8) | 3u;
    out[n++] = VOP2(0x0bu, 5, 5, VGPR(10));
    out[n++] = SOP1(0x01u, EXEC_LO, 20);
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 18, IMM(64), 18);
    out[n++] = SOPC(0x0au, 10, 18);
    int br_ao = n++;
    out[br_ao] = SOPP(0x05u, la_outer - (br_ao + 1));
    out[n++] = SOPP(0x0cu, 0);

    // Phase B: max reduction -> s22
    emit_dpp64(out, &n, 0x0bu, 5);
    out[n++] = VOPC(0xdau, 0, IMM(63));
    out[n++] = VOP1(0x02u, 22, VGPR(5));
    out[n++] = SOP1(0x01u, EXEC_LO, IMM_M1);

    // Phase C: softmax exp + sum -> s23 = inv_sum
    out[n++] = VOP1(0x01u, 5, IMM(0));
    out[n++] = VOP1(0x01u, 1, VGPR(0));
    out[n++] = SOP1(0x00u, 18, IMM(0));
    int lc = n;
    out[n++] = SOP1(0x01u, 20, EXEC_LO);
    out[n++] = VOPC(0xdcu, 1, 10);
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 18, VGPR(2));
    out[n++] = VOP1(0x01u, 4, VGPR(19));
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc510000u; out[n++] = (10u << 24) | 3u;
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP1(0x01u, 11, 22);
    out[n++] = VOP2(0x02u, 10, 11, VGPR(10));
    out[n++] = VOP2(0x05u, 10, 10, LIT); out[n++] = 0x3fb8aa3bu;
    out[n++] = VOP1(0x20u, 10, VGPR(10));
    out[n++] = 0xdc710000u; out[n++] = (10u << 8) | 3u;
    out[n++] = VOP2(0x01u, 5, 5, VGPR(10));
    out[n++] = SOP1(0x01u, EXEC_LO, 20);
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 18, IMM(64), 18);
    out[n++] = SOPC(0x0au, 10, 18);
    int br_c = n++;
    out[br_c] = SOPP(0x05u, lc - (br_c + 1));
    out[n++] = SOPP(0x0cu, 0);

    emit_dpp64(out, &n, 0x01u, 5);
    out[n++] = VOPC(0xdau, 0, IMM(63));
    out[n++] = VOP1(0x22u, 5, VGPR(5));
    out[n++] = VOP1(0x02u, 23, VGPR(5));
    out[n++] = SOP1(0x01u, EXEC_LO, IMM_M1);

    // Phase D: 4x unrolled weighted V sum -> xb[h, d]
    out[n++] = VOP1(0x01u, 1, 15);
    out[n++] = VOP2(0x19u, 14, 1, 6);
    out[n++] = VOP1(0x01u, 15, 7);
    out[n++] = VOP2(0x1cu, 15, 15, IMM(0));

    out[n++] = VOP1(0x01u, 1, VGPR(0));
    out[n++] = SOP1(0x00u, 18, IMM(0));
    int ld_outer = n;
    out[n++] = SOP1(0x01u, 20, EXEC_LO);
    out[n++] = VOPC(0xdcu, 1, 11);
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 6, 22, VGPR(2));
    out[n++] = VOP1(0x01u, 7, VGPR(23));
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP1(0x01u, 8, VGPR(18));
    out[n++] = VOP1(0x01u, 9, VGPR(19));
    out[n++] = VOP1(0x01u, 5, IMM(0));
    out[n++] = SOP1(0x00u, 19, 10);

    out[n++] = SOPC(0x0au, IMM(4), 19);
    int br_skip4 = n++;
    int ld_unroll4 = n;
    out[n++] = 0xdc5d0000u; out[n++] = (24u << 24) | 8u;
    out[n++] = 0xdc500000u; out[n++] = (10u << 24) | 6u;
    out[n++] = VOP2(0x19u, 6, 6, 17);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (11u << 24) | 6u;
    out[n++] = VOP2(0x19u, 6, 6, 17);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (12u << 24) | 6u;
    out[n++] = VOP2(0x19u, 6, 6, 17);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (13u << 24) | 6u;
    out[n++] = VOP2(0x19u, 6, 6, 17);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 8, 8, IMM(16));
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x16u, 5, 10, VGPR(24));
    out[n++] = VOP2(0x16u, 5, 11, VGPR(25));
    out[n++] = VOP2(0x16u, 5, 12, VGPR(26));
    out[n++] = VOP2(0x16u, 5, 13, VGPR(27));
    out[n++] = SOP2(0x01u, 19, IMM(4), 19);
    out[n++] = SOPC(0x09u, IMM(4), 19);
    int br_u4 = n++;
    out[br_u4] = SOPP(0x05u, ld_unroll4 - (br_u4 + 1));

    int ld_tail_check = n;
    out[br_skip4] = SOPP(0x05u, ld_tail_check - (br_skip4 + 1));
    out[n++] = SOPC(0x06u, IMM(0), 19);
    int br_skip1 = n++;
    int ld_inner = n;
    out[n++] = 0xdc510000u; out[n++] = (11u << 24) | 8u;
    out[n++] = 0xdc500000u; out[n++] = (12u << 24) | 6u;
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x16u, 5, 12, VGPR(11));
    out[n++] = VOP2(0x19u, 8, 8, IMM(4));
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 6, 6, 17);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = SOP2(0x01u, 19, IMM(1), 19);
    out[n++] = SOPC(0x08u, IMM(0), 19);
    int br_di = n++;
    out[br_di] = SOPP(0x05u, ld_inner - (br_di + 1));
    int ld_after_tail = n;
    out[br_skip1] = SOPP(0x05u, ld_after_tail - (br_skip1 + 1));

    out[n++] = VOP2(0x05u, 5, 5, 23);
    out[n++] = VOP2(0x19u, 3, 14, VGPR(2));
    out[n++] = VOP1(0x01u, 4, VGPR(15));
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (5u << 8) | 3u;
    out[n++] = SOP1(0x01u, EXEC_LO, 20);
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 18, IMM(64), 18);
    out[n++] = SOPC(0x0au, 11, 18);
    int br_do = n++;
    out[br_do] = SOPP(0x05u, ld_outer - (br_do + 1));

    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}
