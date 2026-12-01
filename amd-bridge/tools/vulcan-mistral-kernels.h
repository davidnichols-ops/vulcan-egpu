// vulcan-mistral-kernels.h — Bare-metal GCN3 (gfx803 / Polaris) compute kernels
// for full GPU-resident 1-doorbell Mistral-7B-Instruct-v0.2 (native Q4_K + Q8_0)
// inference on AMD Radeon RX 470 8GB over Thunderbolt on Apple Silicon.
//
// Key upgrade over Q4_0:
//   - SH_GEMV_Q4_KM + SH_EMBED_Q4_KM execute lossless unpacked Q4_K (and Q4_1/Q4_0)
//     in 16B coalesced SoA format: w_i = d_eff * q_i - m_eff (q_i in 0..15),
//     where (d_eff_f16, m_eff_f16) is packed into one 32-bit dword per 32 weights!
//   - SH_ROPE_LLAMA128 implements standard interleaved RoPE (2d, 2d+1), head_dim=128.
//   - SH_ATTN_GQA4_4K supports 4:1 GQA (32 Q / 8 KV heads) up to 4,096 token context!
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
// 1. SH_GEMV_Q4_KM: 2-Row-Reuse Coalesced 16-lane/row Q4_K (lossless SoA!)
//    Each 32-weight block stores:
//      qs_ptr: 16 bytes (byte l holds w[l] in low nibble, w[l+16] in high nibble)
//      sc_ptr: 4 bytes = uint32_t (low 16b = d_eff fp16, high 16b = m_eff fp16)
//    Weight formula: w_i = d_eff * q_i - m_eff  (q_i in 0..15)
//    Dot product per block: acc += d_eff * dot(q, x) - m_eff * sum(x)
//    USER_SGPR=10:
//      s[0:1]=qs_ptr, s[2:3]=sc_ptr, s[4:5]=x_ptr, s[6:7]=y_ptr, s8=rows, s9=nb (cols/32)
//      s10 = tgid_x (launch groups_x = (rows + 7) / 8)
//    VGPRs=44 (r1=10), SGPRs=24 (r1=2<<6).
// ─────────────────────────────────────────────────────────────────────────────
static int build_gemv_q4_km_shader(uint32_t *out) {
    int n = 0;
    // row0 = (tgid_x << 3) + ((v0 >> 4) << 1)
    out[n++] = SOP2(0x1cu, 11, IMM(3), 10);             // s11 = tgid_x * 8
    out[n++] = VOP2(0x10u, 1, 0, IMM(4));               // v1 = v0 >> 4 (0..3)
    out[n++] = VOP2(0x12u, 1, 1, IMM(1));               // v1 = 0,2,4,6
    out[n++] = VOP2(0x19u, 1, 1, 11);                   // v1 = row0
    out[n++] = VOPC(0xdcu, 1, 8);                       // EXEC = (rows > row0)
    int br_done = n++;

    out[n++] = VOP2(0x13u, 2, 0, IMM(15));              // v2 = lane (0..15)
    out[n++] = VOP2(0x08u, 3, 1, 9);                    // v3 = row0 * nb
    out[n++] = VOP2(0x19u, 3, 3, VGPR(2));              // v3 = block_idx0

    // s13 = nb * 16 (row qs byte stride), s14 = nb * 4 (row sc byte stride)
    out[n++] = SOP2(0x1cu, 13, IMM(4), 9);
    out[n++] = SOP2(0x1cu, 14, IMM(2), 9);

    // qs0_cur in v[6:7], qs1_cur in v[34:35] = qs0_cur + nb*16
    out[n++] = VOP2(0x12u, 4, 3, IMM(4));
    out[n++] = VOP2(0x19u, 6, 4, 0);
    out[n++] = VOP1(0x01u, 7, 1);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 34, 6, 13);
    out[n++] = VOP1(0x01u, 35, VGPR(7));
    out[n++] = VOP2(0x1cu, 35, 35, IMM(0));

    // sc0_cur in v[8:9], sc1_cur in v[36:37] = sc0_cur + nb*4
    out[n++] = VOP2(0x12u, 4, 3, IMM(2));               // block_idx0 * 4 bytes!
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
    // Issue ALL 4 weight loads (row0 qs+sc_dw, row1 qs+sc_dw) concurrently!
    out[n++] = 0xdc5c0000u; out[n++] = (12u << 24) | 6u;  // qs0   -> v[12:15]
    out[n++] = 0xdc500000u; out[n++] = (16u << 24) | 8u;  // sc0dw -> v16 (lo=d0, hi=m0)
    out[n++] = 0xdc5c0000u; out[n++] = (26u << 24) | 34u; // qs1   -> v[26:29]
    out[n++] = 0xdc500000u; out[n++] = (30u << 24) | 36u; // sc1dw -> v30 (lo=d1, hi=m1)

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
            // Unpack (d0, m0) -> (v16, v42) and (d1, m1) -> (v30, v43)
            out[n++] = VOP2(0x10u, 42, 16, IMM(16));    // v42 = sc0dw >> 16
            out[n++] = VOP1(0x0bu, 42, VGPR(42));       // m0 f16->f32
            out[n++] = VOP1(0x0bu, 16, VGPR(16));       // d0 f16->f32
            out[n++] = VOP2(0x10u, 43, 30, IMM(16));    // v43 = sc1dw >> 16
            out[n++] = VOP1(0x0bu, 43, VGPR(43));       // m1 f16->f32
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

    // acc0 += d0*dot0 - m0*sum_x;  acc1 += d1*dot1 - m1*sum_x
    out[n++] = VOP2(0x16u, 3, 32, VGPR(16));            // v3 += d0 * dot0
    out[n++] = VOP2(0x05u, 17, 31, VGPR(42));           // v17 = m0 * sum_x
    out[n++] = VOP2(0x02u, 3, 17, VGPR(3));             // v3 = v3 - v17
    out[n++] = VOP2(0x16u, 4, 33, VGPR(30));            // v4 += d1 * dot1
    out[n++] = VOP2(0x05u, 17, 31, VGPR(43));           // v17 = m1 * sum_x
    out[n++] = VOP2(0x02u, 4, 17, VGPR(4));             // v4 = v4 - v17

    // Advance pointers (16 lanes: qs += 256B, sc += 64B, x += 2048B)
    out[n++] = VOP2(0x19u, 6, 6, LIT); out[n++] = 256u;
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 34, 34, LIT); out[n++] = 256u;
    out[n++] = VOP2(0x1cu, 35, 35, IMM(0));
    out[n++] = VOP2(0x19u, 8, 8, IMM(64));
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 36, 36, IMM(64));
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
//    Used for Q6_K tensors (output.weight, half of wv/wdown) repacked to Q8_0 SoA.
//    USER_SGPR=10: s[0:1]=qs_ptr, s[2:3]=sc_ptr, s[4:5]=x_ptr, s[6:7]=y_ptr, s8=rows, s9=nb, s10=tgid_x
//    VGPRs=44 (r1=10), SGPRs=24 (r1=2<<6). Launch groups_x = (rows + 7) / 8.
// ─────────────────────────────────────────────────────────────────────────────
static int build_gemv_q8_0_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x1cu, 11, IMM(3), 10);
    out[n++] = VOP2(0x10u, 1, 0, IMM(4));
    out[n++] = VOP2(0x12u, 1, 1, IMM(1));
    out[n++] = VOP2(0x19u, 1, 1, 11);
    out[n++] = VOPC(0xdcu, 1, 8);
    int br_done = n++;

    out[n++] = VOP2(0x13u, 2, 0, IMM(15));
    out[n++] = VOP2(0x08u, 3, 1, 9);
    out[n++] = VOP2(0x19u, 3, 3, VGPR(2));

    out[n++] = SOP2(0x1cu, 13, IMM(5), 9);              // s13 = nb * 32
    out[n++] = SOP2(0x1cu, 14, IMM(1), 9);              // s14 = nb * 2

    out[n++] = VOP2(0x12u, 4, 3, IMM(5));
    out[n++] = VOP2(0x19u, 6, 4, 0);
    out[n++] = VOP1(0x01u, 7, 1);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 34, 6, 13);
    out[n++] = VOP1(0x01u, 35, VGPR(7));
    out[n++] = VOP2(0x1cu, 35, 35, IMM(0));

    out[n++] = VOP2(0x12u, 4, 3, IMM(1));
    out[n++] = VOP2(0x19u, 8, 4, 2);
    out[n++] = VOP1(0x01u, 9, 3);
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 36, 8, 14);
    out[n++] = VOP1(0x01u, 37, VGPR(9));
    out[n++] = VOP2(0x1cu, 37, 37, IMM(0));

    out[n++] = VOP2(0x12u, 4, 2, IMM(7));
    out[n++] = VOP2(0x19u, 10, 4, 4);
    out[n++] = VOP1(0x01u, 11, 5);
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));

    out[n++] = VOP1(0x01u, 3, IMM(0));
    out[n++] = VOP1(0x01u, 4, IMM(0));
    out[n++] = SOP2(0x1eu, 12, IMM(4), 9);

    int loop_idx = n;
    out[n++] = 0xdc480000u; out[n++] = (16u << 24) | 8u;
    out[n++] = 0xdc480000u; out[n++] = (30u << 24) | 36u;

    out[n++] = VOP1(0x01u, 38, VGPR(10));
    out[n++] = VOP1(0x01u, 39, VGPR(11));
    out[n++] = VOP1(0x01u, 40, VGPR(6));
    out[n++] = VOP1(0x01u, 41, VGPR(7));
    out[n++] = VOP1(0x01u, 42, VGPR(34));
    out[n++] = VOP1(0x01u, 43, VGPR(35));

    out[n++] = VOP1(0x01u, 31, IMM(0));
    out[n++] = VOP1(0x01u, 32, IMM(0));
    out[n++] = VOP1(0x01u, 33, IMM(0));

    for (int half = 0; half < 2; half++) {
        out[n++] = 0xdc5c0000u; out[n++] = (12u << 24) | 40u;
        out[n++] = 0xdc5c0000u; out[n++] = (26u << 24) | 42u;
        for (int dw = 0; dw < 4; dw++) {
            uint32_t q0 = 12u + (uint32_t)dw;
            uint32_t q1 = 26u + (uint32_t)dw;
            out[n++] = 0xdc5c0000u; out[n++] = (18u << 24) | 38u;
            out[n++] = SOPP(0x0cu, 0);
            if (half == 0 && dw == 0) {
                out[n++] = VOP1(0x0bu, 16, VGPR(16));
                out[n++] = VOP1(0x0bu, 30, VGPR(30));
            }
            for (int b = 0; b < 4; b++) {
                uint32_t xv = 18u + (uint32_t)b;
                out[n++] = VOP2(0x01u, 31, 31, VGPR(xv));
                out[n++] = VOP2(0x13u, 17, q0, LIT); out[n++] = 0xffu;
                out[n++] = VOP1(0x06u, 17, VGPR(17));
                out[n++] = VOP2(0x16u, 32, xv, VGPR(17));
                out[n++] = VOP2(0x13u, 17, q1, LIT); out[n++] = 0xffu;
                out[n++] = VOP1(0x06u, 17, VGPR(17));
                out[n++] = VOP2(0x16u, 33, xv, VGPR(17));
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
            out[n++] = VOP2(0x19u, 40, 40, IMM(16));
            out[n++] = VOP2(0x1cu, 41, 41, IMM(0));
            out[n++] = VOP2(0x19u, 42, 42, IMM(16));
            out[n++] = VOP2(0x1cu, 43, 43, IMM(0));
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
// 3. SH_EMBED_Q4_KM: Dequantize 1 row of Q4_KM SoA embedding table -> dst[0..dim-1]
//    USER_SGPR=8: s[0:1]=row_qs, s[2:3]=row_sc, s[4:5]=dst, s6=dim, s7=0, s8=tgid_x
//    VGPRs=16 (r1=3), SGPRs=16 (r1=1<<6). Launch groups_x = (dim + 63) / 64.
// ─────────────────────────────────────────────────────────────────────────────
static int build_embed_q4_km_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x1cu, 9, IMM(6), 8);               // s9 = tgid_x << 6
    out[n++] = VOP2(0x19u, 1, 0, 9);                    // v1 = idx (0..dim-1)
    out[n++] = VOPC(0xdcu, 1, 6);                       // EXEC = (dim > idx)
    int br_done = n++;

    // blk = idx >> 5; sc_off = blk * 4
    out[n++] = VOP2(0x10u, 2, 1, IMM(5));               // v2 = blk
    out[n++] = VOP2(0x12u, 3, 2, IMM(2));               // v3 = blk * 4
    out[n++] = VOP2(0x19u, 3, 3, 2);                    // v[3:4] = row_sc + blk*4
    out[n++] = VOP1(0x01u, 4, 3);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (5u << 24) | 3u; // sc_dw -> v5

    // in_blk = idx & 31; is_hi = in_blk >> 4; byte_in_blk = in_blk & 15
    out[n++] = VOP2(0x13u, 6, 1, IMM(31));              // v6 = idx & 31
    out[n++] = VOP2(0x10u, 7, 6, IMM(4));               // v7 = is_hi (0 or 1)
    out[n++] = VOP2(0x13u, 8, 6, IMM(15));              // v8 = byte_in_blk (0..15)
    out[n++] = VOP2(0x12u, 9, 2, IMM(4));               // v9 = blk * 16
    out[n++] = VOP2(0x19u, 9, 9, VGPR(8));              // v9 = byte_off = blk*16 + byte_in_blk

    // aligned_off = (byte_off >> 2) << 2
    out[n++] = VOP2(0x10u, 10, 9, IMM(2));
    out[n++] = VOP2(0x12u, 10, 10, IMM(2));
    out[n++] = VOP2(0x19u, 10, 10, 0);                  // v[10:11] = row_qs + aligned_off
    out[n++] = VOP1(0x01u, 11, 1);
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (12u << 24) | 10u;// qs_dw -> v12
    out[n++] = SOPP(0x0cu, 0);

    // Unpack m_eff -> v13, d_eff -> v5
    out[n++] = VOP2(0x10u, 13, 5, IMM(16));
    out[n++] = VOP1(0x0bu, 13, VGPR(13));               // m_eff
    out[n++] = VOP1(0x0bu, 5, VGPR(5));                 // d_eff

    // bit_shift = ((byte_off & 3) << 3) + (is_hi << 2)
    out[n++] = VOP2(0x13u, 8, 9, IMM(3));
    out[n++] = VOP2(0x12u, 8, 8, IMM(3));
    out[n++] = VOP2(0x12u, 7, 7, IMM(2));
    out[n++] = VOP2(0x19u, 8, 8, VGPR(7));

    // q = (qs_dw >> bit_shift) & 15; val = float(q) * d_eff - m_eff
    out[n++] = VOP2(0x10u, 12, 12, VGPR(8));
    out[n++] = VOP2(0x13u, 12, 12, IMM(15));
    out[n++] = VOP1(0x06u, 12, VGPR(12));               // float(q)
    out[n++] = VOP2(0x05u, 12, 12, VGPR(5));            // q * d_eff
    out[n++] = VOP2(0x02u, 12, 13, VGPR(12));           // - m_eff

    out[n++] = VOP2(0x12u, 2, 1, IMM(2));               // idx * 4
    out[n++] = VOP2(0x19u, 3, 2, 4);                    // v[3:4] = dst + idx*4
    out[n++] = VOP1(0x01u, 4, 5);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (12u << 8) | 3u; // store dst[idx] glc
    out[n++] = SOPP(0x0cu, 0);

    int done = n;
    out[br_done] = SOPP(0x08u, done - (br_done + 1));
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. SH_RMSNORM: Full-vector RMSNorm (groups_x = 1)
//    USER_SGPR=10: s[0:1]=x, s[2:3]=w, s[4:5]=o, s6=dim, s7=inv_dim_f32, s8=eps_f32, s9=0, s10=tgid_x
//    VGPRs=16 (r1=3), SGPRs=24 (r1=2<<6).
// ─────────────────────────────────────────────────────────────────────────────
static int build_rmsnorm_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x24u, 11, 6, 10);
    out[n++] = SOP2(0x1cu, 11, IMM(2), 11);
    out[n++] = VOP1(0x01u, 2, 11);
    out[n++] = VOP2(0x19u, 12, 2, 0);
    out[n++] = VOP1(0x01u, 13, 1);
    out[n++] = VOP2(0x1cu, 13, 13, IMM(0));
    out[n++] = VOP2(0x19u, 14, 2, 4);
    out[n++] = VOP1(0x01u, 15, 5);
    out[n++] = VOP2(0x1cu, 15, 15, IMM(0));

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

    emit_dpp64(out, &n, 0x01u, 5);
    out[n++] = VOPC(0xdau, 0, IMM(63));
    out[n++] = VOP2(0x05u, 5, 5, 7);
    out[n++] = VOP2(0x01u, 5, 5, 8);
    out[n++] = VOP1(0x24u, 5, VGPR(5));
    out[n++] = VOP1(0x02u, 13, VGPR(5));
    out[n++] = SOP1(0x01u, EXEC_LO, IMM_M1);

    out[n++] = VOP1(0x01u, 1, VGPR(0));
    out[n++] = SOP1(0x00u, 12, IMM(0));
    int l2 = n;
    out[n++] = VOPC(0xdcu, 1, 6);
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 12, VGPR(2));
    out[n++] = VOP1(0x01u, 4, VGPR(13));
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = VOP2(0x19u, 8, 2, 2);
    out[n++] = VOP1(0x01u, 9, 3);
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (6u << 24) | 3u;
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 8u;
    out[n++] = VOP2(0x19u, 10, 14, VGPR(2));
    out[n++] = VOP1(0x01u, 11, VGPR(15));
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x05u, 6, 6, 13);
    out[n++] = VOP2(0x05u, 6, 6, VGPR(7));
    out[n++] = 0xdc710000u; out[n++] = (6u << 8) | 10u;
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
//    VGPRs=16 (r1=3), SGPRs=24 (r1=2<<6). Launch groups_x = 1.
// ─────────────────────────────────────────────────────────────────────────────
static int build_add_rmsnorm_shader(uint32_t *out) {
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
    out[n++] = VOP2(0x01u, 5, 5, 10);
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
// 6. SH_ROPE_LLAMA128: Standard LLaMA/Mistral interleaved RoPE for head_dim=128
//    Each wavefront handles 1 head h = tgid_x: pairs (2*d, 2*d+1) for d=tid (0..63)!
//    cs_pos layout: [cos[0..63], sin[0..63]] (64 cos floats followed by 64 sin floats = 512 B/pos!)
//    USER_SGPR=6: s[0:1]=vec_base (Q or K), s[2:3]=cs_pos, s4=0, s5=0, s6=tgid_x
//    VGPRs=16 (r1=3), SGPRs=16 (r1=1<<6). Launch groups_x = n_heads (32 for Q, 8 for K).
// ─────────────────────────────────────────────────────────────────────────────
static int build_rope_llama128_shader(uint32_t *out) {
    int n = 0;
    // head_off = tgid_x * 512 (128 * 4 bytes)
    out[n++] = SOP2(0x1cu, 7, IMM(9), 6);               // s7 = tgid_x << 9
    out[n++] = VOP2(0x12u, 1, 0, IMM(2));               // v1 = d * 4 (0..252)
    // cos from cs_pos + d*4; sin from cs_pos + d*4 + 256
    out[n++] = VOP2(0x19u, 2, 1, 2);
    out[n++] = VOP1(0x01u, 3, 3);
    out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (6u << 24) | 2u; // cos -> v6
    out[n++] = VOP2(0x19u, 2, 2, LIT); out[n++] = 256u;
    out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 2u; // sin -> v7

    // Interleaved pair offsets: x0 at head_off + d*8, x1 at x0 + 4!
    out[n++] = VOP2(0x12u, 4, 0, IMM(3));               // v4 = d * 8 (0..504)
    out[n++] = VOP2(0x19u, 4, 4, 7);                    // v4 = head_off + d*8
    out[n++] = VOP2(0x19u, 10, 4, 0);                   // v[10:11] = vec_base + v4
    out[n++] = VOP1(0x01u, 11, 1);
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (8u << 24) | 10u;// x0 -> v8
    out[n++] = VOP2(0x19u, 12, 10, IMM(4));             // v[12:13] = x0_addr + 4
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
//    VGPRs=12 (r1=2), SGPRs=16 (r1=1<<6). Launch groups_x = (count + 63) / 64.
// ─────────────────────────────────────────────────────────────────────────────
static int build_swiglu_shader(uint32_t *out) {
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
// 8. SH_ATTN_GQA4_4K: 4:1 GQA Multi-Head Attention (32 Q / 8 KV heads, hd=128,
//    kv_dim=1024, att stride = 16,384 B/head = up to 4,096 token context!)
//    USER_SGPR=14:
//      s[0:1]=q_base, s[2:3]=kc_layer, s[4:5]=vc_layer, s[6:7]=xb_base,
//      s[8:9]=att_base, s10=n_pos (pos+1), s11=head_size (128), s12=kv_dim (1024),
//      s13=inv_sqrt_hs_f32, s14=tgid_x (=h, 0..31)
//    VGPRs=28 (r1=6), SGPRs=32 (r1=3<<6). Launch groups_x = 32.
// ─────────────────────────────────────────────────────────────────────────────
static int build_attn_gqa4_4k_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x24u, 15, 11, 14);
    out[n++] = SOP2(0x1cu, 15, IMM(2), 15);
    out[n++] = SOP2(0x1eu, 24, IMM(2), 14);             // s24 = h >> 2 (4:1 GQA!)
    out[n++] = SOP2(0x24u, 24, 11, 24);
    out[n++] = SOP2(0x1cu, 24, IMM(2), 24);
    out[n++] = SOP2(0x1cu, 16, IMM(14), 14);            // s16 = h * 16384 (4096 floats!)
    out[n++] = SOP2(0x1cu, 17, IMM(2), 12);             // s17 = kv_dim * 4

    out[n++] = VOP1(0x01u, 1, 15);
    out[n++] = VOP2(0x19u, 16, 1, 0);
    out[n++] = VOP1(0x01u, 17, 1);
    out[n++] = VOP2(0x1cu, 17, 17, IMM(0));

    out[n++] = VOP1(0x01u, 2, 16);
    out[n++] = VOP2(0x19u, 18, 2, 8);
    out[n++] = VOP1(0x01u, 19, 9);
    out[n++] = VOP2(0x1cu, 19, 19, IMM(0));

    out[n++] = VOP1(0x01u, 1, 24);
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

// ─────────────────────────────────────────────────────────────────────────────
// 9. SH_GEMM8_Q4KM: LDS-Cached 256-Thread Batched 8-Token Prefill GEMM!
//    - 256 threads/WG = 16 output rows x 16 lanes/row sharing ONE 16 KiB LDS x_tile!
//    - Cuts global/L2 x[] traffic by 16x and eliminates 32x L2 s_waitcnt stalls!
//    - Reads each Q4_KM weight block ONCE from GDDR5 for all 8 tokens.
//    USER_SGPR=10:
//      s[0:1]=qs_ptr, s[2:3]=sc_ptr, s[4:5]=x_ptr [8, cols], s[6:7]=y_ptr [8, rows],
//      s8=rows (mult of 16), s9=nb (cols/32, mult of 16), s10=tgid_x (groups_x = rows / 16)
//    VGPRs=60 (r1=14), SGPRs=24 (r1=2<<6), LDS=16 KiB (r2 |= 32<<15), NUM_THREAD_X=256.
// ─────────────────────────────────────────────────────────────────────────────
static int build_gemm8_q4_km_shader(uint32_t *out) {
    int n = 0;
    // Initialize m0 = -1 (required on GCN3/gfx803 for LDS bounds!)
    out[n++] = SOP1(0x00u, 0x7cu, IMM_M1);              // s_mov_b32 m0, -1

    // row = (tgid_x << 4) + (v0 >> 4); lane = v0 & 15
    out[n++] = SOP2(0x1cu, 11, IMM(4), 10);             // s11 = tgid_x * 16
    out[n++] = VOP2(0x10u, 1, 0, IMM(4));               // v1 = sub_row (0..15)
    out[n++] = VOP2(0x19u, 1, 1, 11);                   // v1 = row
    out[n++] = VOP2(0x13u, 2, 0, IMM(15));              // v2 = lane (0..15)

    // s13 = x_tok_stride = nb * 128; s14 = y_tok_stride = rows * 4
    out[n++] = SOP2(0x1cu, 13, IMM(7), 9);
    out[n++] = SOP2(0x1cu, 14, IMM(2), 8);

    // block_idx = row * nb + lane
    out[n++] = VOP2(0x08u, 3, 1, 9);
    out[n++] = VOP2(0x19u, 3, 3, VGPR(2));

    // qs_cur in v[11:12] = qs_ptr + block_idx * 16
    out[n++] = VOP2(0x12u, 4, 3, IMM(4));
    out[n++] = VOP2(0x19u, 11, 4, 0);
    out[n++] = VOP1(0x01u, 12, 1);
    out[n++] = VOP2(0x1cu, 12, 12, IMM(0));

    // sc_cur in v[13:14] = sc_ptr + block_idx * 4
    out[n++] = VOP2(0x12u, 4, 3, IMM(2));
    out[n++] = VOP2(0x19u, 13, 4, 2);
    out[n++] = VOP1(0x01u, 14, 3);
    out[n++] = VOP2(0x1cu, 14, 14, IMM(0));

    // Cooperative 256-thread x-tile load pointers into TRANSPOSED bank-conflict-free LDS:
    //   lds_x[t][chunk][lane] at byte offset: t*2048 + chunk*256 + lane*16  (ZERO bank conflicts on ds_read_b128!)
    //   load_t = v0 >> 5 (0..7), load_c = v0 & 31 (0..31)
    //   For c=0..3: idx = c*32 + load_c -> lane = (c<<2) + (load_c>>3), chunk = load_c & 7
    //   lds_wr_addr v57 = load_t*2048 + (load_c & 7)*256 + (load_c >> 3)*16, with ds_write offsets 0, 64, 128, 192!
    //   lds_rd_addr v58 = lane * 16 (all 16 lanes hit distinct 16B-strided banks -> 0 conflicts!)
    out[n++] = VOP2(0x10u, 4, 0, IMM(5));               // v4 = load_t (0..7)
    out[n++] = VOP2(0x13u, 5, 0, IMM(31));              // v5 = load_c (0..31)
    out[n++] = VOP2(0x12u, 6, 5, IMM(4));               // v6 = load_c * 16
    out[n++] = VOP2(0x08u, 7, 4, 13);                   // v7 = load_t * x_tok_stride
    out[n++] = VOP2(0x19u, 7, 7, VGPR(6));              // v7 = byte offset in x
    out[n++] = VOP2(0x19u, 15, 7, 4);                   // v[15:16] = x_ptr + v7
    out[n++] = VOP1(0x01u, 16, 5);
    out[n++] = VOP2(0x1cu, 16, 16, IMM(0));

    out[n++] = VOP2(0x12u, 57, 4, IMM(11));             // v57 = load_t * 2048
    out[n++] = VOP2(0x13u, 6, 5, IMM(7));               // v6 = load_c & 7 (chunk 0..7)
    out[n++] = VOP2(0x12u, 6, 6, IMM(8));               // v6 = chunk * 256
    out[n++] = VOP2(0x19u, 57, 57, VGPR(6));            // v57 += chunk * 256
    out[n++] = VOP2(0x10u, 6, 5, IMM(3));               // v6 = load_c >> 3 (lane_lo 0..3)
    out[n++] = VOP2(0x12u, 6, 6, IMM(4));               // v6 = lane_lo * 16
    out[n++] = VOP2(0x19u, 57, 57, VGPR(6));            // v57 = lds_wr_addr
    out[n++] = VOP2(0x12u, 58, 2, IMM(4));              // v58 = lane * 16 (ZERO bank conflicts!)

    // Zero acc[0..7] in v[3:10]
    for (int t = 0; t < 8; t++) out[n++] = VOP1(0x01u, (uint32_t)(3 + t), IMM(0));
    out[n++] = SOP2(0x1eu, 12, IMM(4), 9);              // s12 = nb / 16

    int loop_idx = n;
    // Issue ALL 4 cooperative x-tile global loads (64B/thread * 256 = 16 KiB) + weight block concurrently!
    out[n++] = 0xdc5c0000u; out[n++] = (17u << 24) | 11u; // qs[0..3] -> v[17:20]
    out[n++] = 0xdc500000u; out[n++] = (21u << 24) | 13u; // sc_dw    -> v21
    out[n++] = 0xdc5c0000u; out[n++] = (39u << 24) | 15u; // x_c0     -> v[39:42]
    out[n++] = VOP2(0x19u, 55, 15, LIT); out[n++] = 512u;
    out[n++] = VOP1(0x01u, 56, VGPR(16));
    out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (43u << 24) | 55u; // x_c1     -> v[43:46]
    out[n++] = VOP2(0x19u, 55, 55, LIT); out[n++] = 512u;
    out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (47u << 24) | 55u; // x_c2     -> v[47:50]
    out[n++] = VOP2(0x19u, 55, 55, LIT); out[n++] = 512u;
    out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (51u << 24) | 55u; // x_c3     -> v[51:54]

    for (int t = 0; t < 8; t++) out[n++] = VOP1(0x01u, (uint32_t)(23 + t), IMM(0)); // dot[0..7]
    for (int t = 0; t < 8; t++) out[n++] = VOP1(0x01u, (uint32_t)(31 + t), IMM(0)); // sumx[0..7]
    out[n++] = SOPP(0x0cu, 0);                            // ONE wait for weights + all 4 x loads!

    // Write 16 KiB x_tile in transposed bank-conflict-free layout + barrier!
    out[n++] = 0xd9be0000u | 0u;   out[n++] = (39u << 8) | 57u;
    out[n++] = 0xd9be0000u | 64u;  out[n++] = (43u << 8) | 57u;
    out[n++] = 0xd9be0000u | 128u; out[n++] = (47u << 8) | 57u;
    out[n++] = 0xd9be0000u | 192u; out[n++] = (51u << 8) | 57u;
    // Unpack (d_eff, m_eff) while ds_writes drain!
    out[n++] = VOP2(0x10u, 22, 21, IMM(16));
    out[n++] = VOP1(0x0bu, 22, VGPR(22));
    out[n++] = VOP1(0x0bu, 21, VGPR(21));
    out[n++] = SOPP(0x0cu, 0x007f);                       // s_waitcnt lgkmcnt(0)
    out[n++] = SOPP(0x0au, 0);                            // s_barrier (LDS tile ready!)

    for (int dw = 0; dw < 4; dw++) {
        uint32_t qv = 17u + (uint32_t)dw;
        for (int b = 0; b < 4; b++) {
            uint32_t wlo = 39u + (uint32_t)b;
            uint32_t whi = 43u + (uint32_t)b;
            out[n++] = VOP2(0x13u, wlo, qv, IMM(15));
            out[n++] = VOP1(0x06u, wlo, VGPR(wlo));
            out[n++] = VOP2(0x10u, qv, qv, IMM(4));
            out[n++] = VOP2(0x13u, whi, qv, IMM(15));
            out[n++] = VOP1(0x06u, whi, VGPR(whi));
            if (b < 3) out[n++] = VOP2(0x10u, qv, qv, IMM(4));
        }
        // Bank-conflict-free ds_read_b128 + lgkmcnt(1) pipelining!
        for (int t = 0; t < 8; t++) {
            uint32_t dt = 23u + (uint32_t)t;
            uint32_t sx = 31u + (uint32_t)t;
            uint32_t off_lo = (uint32_t)(t * 2048 + dw * 256);
            uint32_t off_hi = (uint32_t)(t * 2048 + (dw + 4) * 256);
            out[n++] = 0xd9fe0000u | off_lo; out[n++] = (47u << 24) | 58u;
            out[n++] = 0xd9fe0000u | off_hi; out[n++] = (51u << 24) | 58u;
            out[n++] = SOPP(0x0cu, 0x017f); // lgkmcnt(1): overlap x_hi read with x_lo VALU!
            for (int b = 0; b < 4; b++) {
                out[n++] = VOP2(0x01u, sx, sx, VGPR(47 + b));
                out[n++] = VOP2(0x16u, dt, (uint32_t)(47 + b), VGPR(39 + b));
            }
            out[n++] = SOPP(0x0cu, 0x007f); // lgkmcnt(0): x_hi ready!
            for (int b = 0; b < 4; b++) {
                out[n++] = VOP2(0x01u, sx, sx, VGPR(51 + b));
                out[n++] = VOP2(0x16u, dt, (uint32_t)(51 + b), VGPR(43 + b));
            }
        }
    }

    // acc[t] += d_eff * dot[t] - m_eff * sumx[t] for t = 0..7
    for (int t = 0; t < 8; t++) {
        uint32_t ac = 3u + (uint32_t)t;
        out[n++] = VOP2(0x16u, ac, (uint32_t)(23 + t), VGPR(21));
        out[n++] = VOP2(0x05u, 59, (uint32_t)(31 + t), VGPR(22));
        out[n++] = VOP2(0x02u, ac, 59, VGPR(ac));
    }

    // Advance tile pointers + barrier before next tile overwrites LDS!
    out[n++] = VOP2(0x19u, 11, 11, LIT); out[n++] = 256u;
    out[n++] = VOP2(0x1cu, 12, 12, IMM(0));
    out[n++] = VOP2(0x19u, 13, 13, IMM(64));
    out[n++] = VOP2(0x1cu, 14, 14, IMM(0));
    out[n++] = VOP2(0x19u, 15, 15, LIT); out[n++] = 2048u;
    out[n++] = VOP2(0x1cu, 16, 16, IMM(0));

    out[n++] = SOPP(0x0au, 0);                          // s_barrier before next ds_write_b128!
    out[n++] = SOP2(0x01u, 12, IMM(1), 12);
    out[n++] = SOPC(0x08u, IMM(0), 12);
    int br_loop = n++;
    out[br_loop] = SOPP(0x05u, loop_idx - (br_loop + 1));

    for (int t = 0; t < 8; t++) emit_dpp16_sum(out, &n, (uint32_t)(3 + t));

    out[n++] = VOPC(0xdau, 2, IMM(0));
    out[n++] = VOP2(0x12u, 55, 1, IMM(2));
    out[n++] = VOP2(0x19u, 55, 55, 6);
    out[n++] = VOP1(0x01u, 56, 7);
    out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
    for (int t = 0; t < 8; t++) {
        out[n++] = 0xdc710000u; out[n++] = ((uint32_t)(3 + t) << 8) | 55u;
        if (t < 7) {
            out[n++] = VOP2(0x19u, 55, 55, 14);
            out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
        }
    }
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 10. SH_GEMM8_Q8: LDS-Cached 256-Thread Batched 8-Token Prefill GEMM for Q8_0 SoA
//     USER_SGPR=10, VGPRs=60 (r1=14), SGPRs=24 (r1=2<<6), LDS=16 KiB, NUM_THREAD_X=256.
// ─────────────────────────────────────────────────────────────────────────────
static int build_gemm8_q8_0_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP1(0x00u, 0x7cu, IMM_M1);              // s_mov_b32 m0, -1

    out[n++] = SOP2(0x1cu, 11, IMM(4), 10);             // s11 = tgid_x * 16
    out[n++] = VOP2(0x10u, 1, 0, IMM(4));
    out[n++] = VOP2(0x19u, 1, 1, 11);                   // v1 = row
    out[n++] = VOP2(0x13u, 2, 0, IMM(15));              // v2 = lane (0..15)

    out[n++] = SOP2(0x1cu, 13, IMM(7), 9);              // s13 = x_tok_stride
    out[n++] = SOP2(0x1cu, 14, IMM(2), 8);              // s14 = y_tok_stride

    out[n++] = VOP2(0x08u, 3, 1, 9);
    out[n++] = VOP2(0x19u, 3, 3, VGPR(2));              // block_idx

    // qs_cur in v[11:12] = qs_ptr + block_idx * 32
    out[n++] = VOP2(0x12u, 4, 3, IMM(5));
    out[n++] = VOP2(0x19u, 11, 4, 0);
    out[n++] = VOP1(0x01u, 12, 1);
    out[n++] = VOP2(0x1cu, 12, 12, IMM(0));

    // sc_cur in v[13:14] = sc_ptr + block_idx * 2
    out[n++] = VOP2(0x12u, 4, 3, IMM(1));
    out[n++] = VOP2(0x19u, 13, 4, 2);
    out[n++] = VOP1(0x01u, 14, 3);
    out[n++] = VOP2(0x1cu, 14, 14, IMM(0));

    // Cooperative 256-thread x-tile load pointers into TRANSPOSED bank-conflict-free LDS
    out[n++] = VOP2(0x10u, 4, 0, IMM(5));
    out[n++] = VOP2(0x13u, 5, 0, IMM(31));
    out[n++] = VOP2(0x12u, 6, 5, IMM(4));
    out[n++] = VOP2(0x08u, 7, 4, 13);
    out[n++] = VOP2(0x19u, 7, 7, VGPR(6));
    out[n++] = VOP2(0x19u, 15, 7, 4);
    out[n++] = VOP1(0x01u, 16, 5);
    out[n++] = VOP2(0x1cu, 16, 16, IMM(0));

    out[n++] = VOP2(0x12u, 57, 4, IMM(11));
    out[n++] = VOP2(0x13u, 6, 5, IMM(7));
    out[n++] = VOP2(0x12u, 6, 6, IMM(8));
    out[n++] = VOP2(0x19u, 57, 57, VGPR(6));
    out[n++] = VOP2(0x10u, 6, 5, IMM(3));
    out[n++] = VOP2(0x12u, 6, 6, IMM(4));
    out[n++] = VOP2(0x19u, 57, 57, VGPR(6));
    out[n++] = VOP2(0x12u, 58, 2, IMM(4));              // v58 = lane * 16 (ZERO bank conflicts!)

    for (int t = 0; t < 8; t++) out[n++] = VOP1(0x01u, (uint32_t)(3 + t), IMM(0));
    out[n++] = SOP2(0x1eu, 12, IMM(4), 9);

    int loop_idx = n;
    out[n++] = 0xdc480000u; out[n++] = (21u << 24) | 13u;
    out[n++] = 0xdc5c0000u; out[n++] = (17u << 24) | 11u;
    out[n++] = 0xdc5c0000u; out[n++] = (39u << 24) | 15u;
    out[n++] = VOP2(0x19u, 55, 15, LIT); out[n++] = 512u;
    out[n++] = VOP1(0x01u, 56, VGPR(16));
    out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (43u << 24) | 55u;
    out[n++] = VOP2(0x19u, 55, 55, LIT); out[n++] = 512u;
    out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (47u << 24) | 55u;
    out[n++] = VOP2(0x19u, 55, 55, LIT); out[n++] = 512u;
    out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (51u << 24) | 55u;

    for (int t = 0; t < 8; t++) out[n++] = VOP1(0x01u, (uint32_t)(23 + t), IMM(0));
    for (int t = 0; t < 8; t++) out[n++] = VOP1(0x01u, (uint32_t)(31 + t), IMM(0));
    out[n++] = SOPP(0x0cu, 0);

    out[n++] = 0xd9be0000u | 0u;   out[n++] = (39u << 8) | 57u;
    out[n++] = 0xd9be0000u | 64u;  out[n++] = (43u << 8) | 57u;
    out[n++] = 0xd9be0000u | 128u; out[n++] = (47u << 8) | 57u;
    out[n++] = 0xd9be0000u | 192u; out[n++] = (51u << 8) | 57u;
    out[n++] = VOP1(0x0bu, 21, VGPR(21));
    out[n++] = SOPP(0x0cu, 0x007f);
    out[n++] = SOPP(0x0au, 0);

    for (int half = 0; half < 2; half++) {
        if (half == 1) {
            out[n++] = VOP2(0x19u, 55, 11, IMM(16));
            out[n++] = VOP1(0x01u, 56, VGPR(12));
            out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
            out[n++] = 0xdc5c0000u; out[n++] = (17u << 24) | 55u;
            out[n++] = SOPP(0x0cu, 0);
        }
        for (int dw2 = 0; dw2 < 2; dw2++) {
            uint32_t qv0 = 17u + (uint32_t)(dw2 * 2);
            uint32_t qv1 = 18u + (uint32_t)(dw2 * 2);
            for (int b = 0; b < 4; b++) {
                uint32_t w0 = 39u + (uint32_t)b;
                uint32_t w1 = 43u + (uint32_t)b;
                out[n++] = VOP2(0x13u, w0, qv0, LIT); out[n++] = 0xffu;
                out[n++] = VOP1(0x06u, w0, VGPR(w0));
                out[n++] = VOP2(0x13u, w1, qv1, LIT); out[n++] = 0xffu;
                out[n++] = VOP1(0x06u, w1, VGPR(w1));
                if (b < 3) {
                    out[n++] = VOP2(0x10u, qv0, qv0, IMM(8));
                    out[n++] = VOP2(0x10u, qv1, qv1, IMM(8));
                }
            }
            for (int t = 0; t < 8; t++) {
                uint32_t dt = 23u + (uint32_t)t;
                uint32_t sx = 31u + (uint32_t)t;
                uint32_t c0 = (uint32_t)(half * 4 + dw2 * 2);
                uint32_t off0 = (uint32_t)(t * 2048 + c0 * 256);
                uint32_t off1 = (uint32_t)(t * 2048 + (c0 + 1) * 256);
                out[n++] = 0xd9fe0000u | off0; out[n++] = (47u << 24) | 58u;
                out[n++] = 0xd9fe0000u | off1; out[n++] = (51u << 24) | 58u;
                out[n++] = SOPP(0x0cu, 0x017f);
                for (int b = 0; b < 4; b++) {
                    out[n++] = VOP2(0x01u, sx, sx, VGPR(47 + b));
                    out[n++] = VOP2(0x16u, dt, (uint32_t)(47 + b), VGPR(39 + b));
                }
                out[n++] = SOPP(0x0cu, 0x007f);
                for (int b = 0; b < 4; b++) {
                    out[n++] = VOP2(0x01u, sx, sx, VGPR(51 + b));
                    out[n++] = VOP2(0x16u, dt, (uint32_t)(51 + b), VGPR(43 + b));
                }
            }
        }
    }

    for (int t = 0; t < 8; t++) {
        uint32_t dt = 23u + (uint32_t)t;
        out[n++] = VOP2(0x16u, dt, (uint32_t)(31 + t), LIT); out[n++] = 0xc3000000u;
        out[n++] = VOP2(0x16u, (uint32_t)(3 + t), dt, VGPR(21));
    }

    out[n++] = VOP2(0x19u, 11, 11, LIT); out[n++] = 512u;
    out[n++] = VOP2(0x1cu, 12, 12, IMM(0));
    out[n++] = VOP2(0x19u, 13, 13, IMM(32));
    out[n++] = VOP2(0x1cu, 14, 14, IMM(0));
    out[n++] = VOP2(0x19u, 15, 15, LIT); out[n++] = 2048u;
    out[n++] = VOP2(0x1cu, 16, 16, IMM(0));

    out[n++] = SOPP(0x0au, 0);                          // s_barrier before next ds_write_b128!
    out[n++] = SOP2(0x01u, 12, IMM(1), 12);
    out[n++] = SOPC(0x08u, IMM(0), 12);
    int br_loop = n++;
    out[br_loop] = SOPP(0x05u, loop_idx - (br_loop + 1));

    for (int t = 0; t < 8; t++) emit_dpp16_sum(out, &n, (uint32_t)(3 + t));

    out[n++] = VOPC(0xdau, 2, IMM(0));
    out[n++] = VOP2(0x12u, 55, 1, IMM(2));
    out[n++] = VOP2(0x19u, 55, 55, 6);
    out[n++] = VOP1(0x01u, 56, 7);
    out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
    for (int t = 0; t < 8; t++) {
        out[n++] = 0xdc710000u; out[n++] = ((uint32_t)(3 + t) << 8) | 55u;
        if (t < 7) {
            out[n++] = VOP2(0x19u, 55, 55, 14);
            out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
        }
    }
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 11. SH_EMBED_Q8: Dequantize 1 row of Q8_0 SoA embedding table -> dst[0..dim-1]
//     USER_SGPR=8: s[0:1]=row_qs, s[2:3]=row_sc, s[4:5]=dst, s6=dim, s7=0, s8=tgid_x
//     VGPRs=12 (r1=2), SGPRs=16 (r1=1<<6). Launch groups_x = (dim + 63) / 64.
// ─────────────────────────────────────────────────────────────────────────────
static int build_embed_q8_0_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x1cu, 9, IMM(6), 8);
    out[n++] = VOP2(0x19u, 1, 0, 9);
    out[n++] = VOPC(0xdcu, 1, 6);
    int br_done = n++;

    out[n++] = VOP2(0x10u, 2, 1, IMM(5));
    out[n++] = VOP2(0x12u, 2, 2, IMM(1));
    out[n++] = VOP2(0x19u, 3, 2, 2);
    out[n++] = VOP1(0x01u, 4, 3);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc480000u; out[n++] = (5u << 24) | 3u;

    out[n++] = VOP2(0x10u, 6, 1, IMM(2));
    out[n++] = VOP2(0x12u, 6, 6, IMM(2));
    out[n++] = VOP2(0x19u, 7, 6, 0);
    out[n++] = VOP1(0x01u, 8, 1);
    out[n++] = VOP2(0x1cu, 8, 8, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (9u << 24) | 7u;
    out[n++] = SOPP(0x0cu, 0);

    out[n++] = VOP1(0x0bu, 5, VGPR(5));
    out[n++] = VOP2(0x13u, 6, 1, IMM(3));
    out[n++] = VOP2(0x12u, 6, 6, IMM(3));
    out[n++] = VOP2(0x10u, 9, 9, VGPR(6));
    out[n++] = VOP2(0x13u, 9, 9, LIT); out[n++] = 0xffu;
    out[n++] = VOP1(0x06u, 9, VGPR(9));
    out[n++] = VOP2(0x01u, 9, 9, LIT); out[n++] = 0xc3000000u;
    out[n++] = VOP2(0x05u, 9, 9, VGPR(5));

    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 2, 4);
    out[n++] = VOP1(0x01u, 4, 5);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (9u << 8) | 3u;
    out[n++] = SOPP(0x0cu, 0);

    int done = n;
    out[br_done] = SOPP(0x08u, done - (br_done + 1));
    out[n++] = SOPP(0x01u, 0);
    return n;
}
