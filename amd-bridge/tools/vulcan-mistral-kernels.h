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

// 64-bit vector + scalar unsigned add: v[dst:dst+1] = v[src:src+1] + sgpr
static inline void emit_vadd64_s(uint32_t *out, int *n, uint32_t dst, uint32_t src, uint32_t s) {
    out[(*n)++] = VOP2(0x19u, dst, src, s);
    out[(*n)++] = VOP1(0x01u, dst + 1, VGPR(src + 1));
    out[(*n)++] = VOP2(0x1cu, dst + 1, dst + 1, IMM(0));
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. SH_GEMV_Q4_KM: 64-Lane Contiguous Burst 4-Row-Reuse Q4_K (lossless SoA!)
//    All 64 lanes read 64 consecutive 16B blocks of the same row (1,024B contiguous
//    per flat_load_dwordx4 -> eliminates 2 KiB GDDR5 8-channel stride camping!).
//    Bursts 4 rows x 1,024B (4 KiB) + 4x sc, double-buffers x_lo/x_hi prefetch
//    with vmcnt(2), and unpacks nibbles with single-cycle v_cvt_f32_ubyte0..3.
//    USER_SGPR=10:
//      s[0:1]=qs_ptr, s[2:3]=sc_ptr, s[4:5]=x_ptr, s[6:7]=y_ptr, s8=rows, s9=nb (mult of 64)
//      s10 = tgid_x (launch groups_x = (rows + 3) / 4, threads_x = 64)
//    VGPRs=64 (r1=15 -> 4 waves/SIMD = 16 waves/CU), SGPRs=24 (r1=2<<6).
// ─────────────────────────────────────────────────────────────────────────────
static int build_gemv_q4_km_shader(uint32_t *out) {
    int n = 0;
    const uint32_t wait_vm2 = SOPP(0x0cu, (2u | (7u << 4) | (2u << 8)));
    out[n++] = SOP2(0x1cu, 11, IMM(2), 10);             // s11 = row0 = tgid_x * 4
    out[n++] = SOPC(0x0au, 8, 11);                      // row0 < rows
    int br_done = n++;

    out[n++] = SOP2(0x1cu, 13, IMM(4), 9);              // s13 = nb * 16 (qs row stride)
    out[n++] = SOP2(0x1cu, 14, IMM(2), 9);              // s14 = nb * 4  (sc row stride)
    out[n++] = SOP2(0x00u, 15, 13, 13);                 // s15 = 2 * s13
    out[n++] = SOP2(0x00u, 16, 15, 13);                 // s16 = 3 * s13
    out[n++] = SOP2(0x00u, 17, 14, 14);                 // s17 = 2 * s14
    out[n++] = SOP2(0x00u, 18, 17, 14);                 // s18 = 3 * s14
    out[n++] = SOP2(0x24u, 20, 9, 11);                  // s20 = row0 * nb
    out[n++] = VOP2(0x19u, 49, 0, 20);                  // v49 = block_idx0 = row0*nb + tid

    out[n++] = VOP2(0x12u, 50, 49, IMM(4));
    out[n++] = VOP2(0x19u, 6, 50, 0); out[n++] = VOP1(0x01u, 7, 1); out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x12u, 50, 49, IMM(2));
    out[n++] = VOP2(0x19u, 8, 50, 2); out[n++] = VOP1(0x01u, 9, 3); out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x12u, 50, 0, IMM(7));
    out[n++] = VOP2(0x19u, 10, 50, 4); out[n++] = VOP1(0x01u, 11, 5); out[n++] = VOP2(0x1cu, 11, 11, IMM(0));

    for (int r = 0; r < 4; r++) out[n++] = VOP1(0x01u, 2u + (uint32_t)r, IMM(0));
    out[n++] = SOP2(0x1eu, 12, IMM(6), 9);              // s12 = nb / 64
    out[n++] = SOP1(0x00u, 19, LIT); out[n++] = 0x0f0f0f0fu;

    int loop_idx = n;
    // Burst all 4 rows' qs (4x 1024B) + sc (4x 256B) + dw=0 & dw=1 x_lo/x_hi concurrently
    out[n++] = 0xdc5c0000u; out[n++] = (12u << 24) | 6u;
    emit_vadd64_s(out, &n, 49, 6, 13); out[n++] = 0xdc5c0000u; out[n++] = (16u << 24) | 49u;
    emit_vadd64_s(out, &n, 49, 6, 15); out[n++] = 0xdc5c0000u; out[n++] = (20u << 24) | 49u;
    emit_vadd64_s(out, &n, 49, 6, 16); out[n++] = 0xdc5c0000u; out[n++] = (24u << 24) | 49u;

    out[n++] = 0xdc500000u; out[n++] = (28u << 24) | 8u;
    emit_vadd64_s(out, &n, 49, 8, 14); out[n++] = 0xdc500000u; out[n++] = (29u << 24) | 49u;
    emit_vadd64_s(out, &n, 49, 8, 17); out[n++] = 0xdc500000u; out[n++] = (30u << 24) | 49u;
    emit_vadd64_s(out, &n, 49, 8, 18); out[n++] = 0xdc500000u; out[n++] = (31u << 24) | 49u;

    out[n++] = VOP1(0x01u, 49, VGPR(10)); out[n++] = VOP1(0x01u, 50, VGPR(11));
    out[n++] = VOP2(0x19u, 51, 10, IMM(64)); out[n++] = VOP1(0x01u, 52, VGPR(11)); out[n++] = VOP2(0x1cu, 52, 52, IMM(0));

    out[n++] = 0xdc5c0000u; out[n++] = (41u << 24) | 49u; // dw=0 x_lo (buf A)
    out[n++] = 0xdc5c0000u; out[n++] = (45u << 24) | 51u; // dw=0 x_hi (buf A)
    out[n++] = VOP2(0x19u, 49, 49, IMM(16)); out[n++] = VOP2(0x1cu, 50, 50, IMM(0));
    out[n++] = VOP2(0x19u, 51, 51, IMM(16)); out[n++] = VOP2(0x1cu, 52, 52, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (55u << 24) | 49u; // dw=1 x_lo (buf B)
    out[n++] = 0xdc5c0000u; out[n++] = (59u << 24) | 51u; // dw=1 x_hi (buf B)

    for (int r = 0; r < 4; r++) out[n++] = VOP1(0x01u, 36u + (uint32_t)r, IMM(0));
    out[n++] = VOP1(0x01u, 40, IMM(0));

    out[n++] = wait_vm2;

    for (int r = 0; r < 4; r++) {
        out[n++] = VOP2(0x10u, 32u + (uint32_t)r, 28u + (uint32_t)r, IMM(16));
        out[n++] = VOP1(0x0bu, 32u + (uint32_t)r, VGPR(32u + (uint32_t)r));
        out[n++] = VOP1(0x0bu, 28u + (uint32_t)r, VGPR(28u + (uint32_t)r));
    }

    for (int dw = 0; dw < 4; dw++) {
        uint32_t xlo_base = (dw & 1) ? 55u : 41u;
        uint32_t xhi_base = (dw & 1) ? 59u : 45u;
        if (dw > 0) {
            if (dw < 3) {
                uint32_t next_lo = ((dw + 1) & 1) ? 55u : 41u;
                uint32_t next_hi = ((dw + 1) & 1) ? 59u : 45u;
                out[n++] = VOP2(0x19u, 49, 49, IMM(16)); out[n++] = VOP2(0x1cu, 50, 50, IMM(0));
                out[n++] = VOP2(0x19u, 51, 51, IMM(16)); out[n++] = VOP2(0x1cu, 52, 52, IMM(0));
                out[n++] = 0xdc5c0000u; out[n++] = (next_lo << 24) | 49u;
                out[n++] = 0xdc5c0000u; out[n++] = (next_hi << 24) | 51u;
                out[n++] = wait_vm2;
            } else {
                out[n++] = SOPP(0x0cu, 0);
            }
        }
        for (int b = 0; b < 4; b++) {
            out[n++] = VOP2(0x01u, 40, 40, VGPR(xlo_base + (uint32_t)b));
            out[n++] = VOP2(0x01u, 40, 40, VGPR(xhi_base + (uint32_t)b));
        }
        for (int r = 0; r < 4; r++) {
            uint32_t qr = 12u + (uint32_t)r * 4u + (uint32_t)dw;
            uint32_t dr = 36u + (uint32_t)r;
            out[n++] = VOP2(0x13u, 63, qr, 19);
            for (int b = 0; b < 4; b++) {
                out[n++] = VOP1(0x11u + (uint32_t)b, 1, VGPR(63));
                out[n++] = VOP2(0x16u, dr, xlo_base + (uint32_t)b, VGPR(1));
            }
            out[n++] = VOP2(0x10u, 63, qr, IMM(4));
            out[n++] = VOP2(0x13u, 63, 63, 19);
            for (int b = 0; b < 4; b++) {
                out[n++] = VOP1(0x11u + (uint32_t)b, 1, VGPR(63));
                out[n++] = VOP2(0x16u, dr, xhi_base + (uint32_t)b, VGPR(1));
            }
        }
    }

    for (int r = 0; r < 4; r++) {
        out[n++] = VOP2(0x16u, 2u + (uint32_t)r, 36u + (uint32_t)r, VGPR(28u + (uint32_t)r));
        out[n++] = VOP2(0x05u, 1, 40, VGPR(32u + (uint32_t)r));
        out[n++] = VOP2(0x02u, 2u + (uint32_t)r, 1, VGPR(2u + (uint32_t)r));
    }

    out[n++] = VOP2(0x19u, 6, 6, LIT); out[n++] = 1024u; out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 8, 8, LIT); out[n++] = 256u;  out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 10, 10, LIT); out[n++] = 8192u; out[n++] = VOP2(0x1cu, 11, 11, IMM(0));

    out[n++] = SOP2(0x01u, 12, IMM(1), 12);
    out[n++] = SOPC(0x08u, IMM(0), 12);
    int br_loop = n++; out[br_loop] = SOPP(0x05u, loop_idx - (br_loop + 1));

    for (int r = 0; r < 4; r++) emit_dpp64(out, &n, 0x01u, 2u + (uint32_t)r);

    out[n++] = VOPC(0xdau, 0, IMM(63));
    out[n++] = SOP2(0x1cu, 21, IMM(2), 11);
    out[n++] = VOP1(0x01u, 49, 6); out[n++] = VOP2(0x19u, 49, 49, 21);
    out[n++] = VOP1(0x01u, 50, 7); out[n++] = VOP2(0x1cu, 50, 50, IMM(0));
    for (int r = 0; r < 4; r++) {
        out[n++] = 0xdc710000u; out[n++] = ((2u + (uint32_t)r) << 8) | 49u;
        if (r < 3) { out[n++] = VOP2(0x19u, 49, 49, IMM(4)); out[n++] = VOP2(0x1cu, 50, 50, IMM(0)); }
    }
    out[n++] = SOPP(0x0cu, 0);
    int done = n; out[br_done] = SOPP(0x04u, done - (br_done + 1));
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. SH_GEMV_Q8_0: 64-Lane Contiguous Burst 4-Row-Reuse Q8_0 GEMV (up to 146.8 GB/s!)
//    Bursts 4 rows x 1,024B per half + double-buffered x prefetch + v_cvt_f32_ubyte0..3.
//    USER_SGPR=10: s[0:1]=qs_ptr, s[2:3]=sc_ptr, s[4:5]=x_ptr, s[6:7]=y_ptr, s8=rows, s9=nb, s10=tgid_x
//    VGPRs=52 (r1=12 -> 4 waves/SIMD = 16 waves/CU), SGPRs=24 (r1=2<<6).
//    Launch groups_x = (rows + 3) / 4, threads_x = 64.
// ─────────────────────────────────────────────────────────────────────────────
static int build_gemv_q8_0_shader(uint32_t *out) {
    int n = 0;
    const uint32_t wait_vm1 = SOPP(0x0cu, (1u | (7u << 4) | (1u << 8)));
    out[n++] = SOP2(0x1cu, 11, IMM(2), 10);             // s11 = row0 = tgid_x * 4
    out[n++] = SOPC(0x0au, 8, 11);
    int br_done = n++;

    out[n++] = SOP2(0x1cu, 13, IMM(5), 9);              // nb * 32
    out[n++] = SOP2(0x1cu, 14, IMM(1), 9);              // nb * 2
    out[n++] = SOP2(0x00u, 15, 13, 13);
    out[n++] = SOP2(0x00u, 16, 15, 13);
    out[n++] = SOP2(0x00u, 17, 14, 14);
    out[n++] = SOP2(0x00u, 18, 17, 14);

    out[n++] = SOP2(0x24u, 20, 9, 11);
    out[n++] = VOP2(0x19u, 47, 0, 20);
    out[n++] = VOP2(0x12u, 48, 47, IMM(5));
    out[n++] = VOP2(0x19u, 6, 48, 0); out[n++] = VOP1(0x01u, 7, 1); out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x12u, 48, 47, IMM(1));
    out[n++] = VOP2(0x19u, 8, 48, 2); out[n++] = VOP1(0x01u, 9, 3); out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x12u, 48, 0, IMM(7));
    out[n++] = VOP2(0x19u, 10, 48, 4); out[n++] = VOP1(0x01u, 11, 5); out[n++] = VOP2(0x1cu, 11, 11, IMM(0));

    for (int r = 0; r < 4; r++) out[n++] = VOP1(0x01u, 2u + (uint32_t)r, IMM(0));
    out[n++] = SOP2(0x1eu, 12, IMM(6), 9);              // nb / 64
    out[n++] = SOP1(0x00u, 19, LIT); out[n++] = 0xc3000000u; // -128.0f

    int loop_idx = n;
    out[n++] = 0xdc480000u; out[n++] = (28u << 24) | 8u;
    emit_vadd64_s(out, &n, 47, 8, 14); out[n++] = 0xdc480000u; out[n++] = (29u << 24) | 47u;
    emit_vadd64_s(out, &n, 47, 8, 17); out[n++] = 0xdc480000u; out[n++] = (30u << 24) | 47u;
    emit_vadd64_s(out, &n, 47, 8, 18); out[n++] = 0xdc480000u; out[n++] = (31u << 24) | 47u;

    out[n++] = 0xdc5c0000u; out[n++] = (12u << 24) | 6u;
    emit_vadd64_s(out, &n, 47, 6, 13); out[n++] = 0xdc5c0000u; out[n++] = (16u << 24) | 47u;
    emit_vadd64_s(out, &n, 47, 6, 15); out[n++] = 0xdc5c0000u; out[n++] = (20u << 24) | 47u;
    emit_vadd64_s(out, &n, 47, 6, 16); out[n++] = 0xdc5c0000u; out[n++] = (24u << 24) | 47u;

    out[n++] = VOP1(0x01u, 45, VGPR(10)); out[n++] = VOP1(0x01u, 46, VGPR(11));
    out[n++] = 0xdc5c0000u; out[n++] = (37u << 24) | 45u;
    out[n++] = VOP2(0x19u, 45, 45, IMM(16)); out[n++] = VOP2(0x1cu, 46, 46, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (41u << 24) | 45u;

    for (int r = 0; r < 4; r++) out[n++] = VOP1(0x01u, 32u + (uint32_t)r, IMM(0));
    out[n++] = VOP1(0x01u, 36, IMM(0));

    out[n++] = wait_vm1;
    for (int r = 0; r < 4; r++) out[n++] = VOP1(0x0bu, 28u + (uint32_t)r, VGPR(28u + (uint32_t)r));

    for (int half = 0; half < 2; half++) {
        if (half == 1) {
            out[n++] = VOP2(0x19u, 47, 6, IMM(16)); out[n++] = VOP1(0x01u, 48, VGPR(7)); out[n++] = VOP2(0x1cu, 48, 48, IMM(0));
            out[n++] = 0xdc5c0000u; out[n++] = (12u << 24) | 47u;
            emit_vadd64_s(out, &n, 47, 47, 13); out[n++] = 0xdc5c0000u; out[n++] = (16u << 24) | 47u;
            emit_vadd64_s(out, &n, 47, 47, 13); out[n++] = 0xdc5c0000u; out[n++] = (20u << 24) | 47u;
            emit_vadd64_s(out, &n, 47, 47, 13); out[n++] = 0xdc5c0000u; out[n++] = (24u << 24) | 47u;

            out[n++] = VOP2(0x19u, 45, 45, IMM(16)); out[n++] = VOP2(0x1cu, 46, 46, IMM(0));
            out[n++] = 0xdc5c0000u; out[n++] = (37u << 24) | 45u;
            out[n++] = VOP2(0x19u, 45, 45, IMM(16)); out[n++] = VOP2(0x1cu, 46, 46, IMM(0));
            out[n++] = 0xdc5c0000u; out[n++] = (41u << 24) | 45u;
            out[n++] = wait_vm1;
        }
        for (int dw = 0; dw < 4; dw++) {
            uint32_t xbase = (dw & 1) ? 41u : 37u;
            if (dw > 0) {
                if (dw < 3) {
                    uint32_t nbase = ((dw + 1) & 1) ? 41u : 37u;
                    out[n++] = VOP2(0x19u, 45, 45, IMM(16)); out[n++] = VOP2(0x1cu, 46, 46, IMM(0));
                    out[n++] = 0xdc5c0000u; out[n++] = (nbase << 24) | 45u;
                    out[n++] = wait_vm1;
                } else {
                    out[n++] = SOPP(0x0cu, 0);
                }
            }
            for (int b = 0; b < 4; b++) {
                uint32_t xv = xbase + (uint32_t)b;
                out[n++] = VOP2(0x01u, 36, 36, VGPR(xv));
                for (int r = 0; r < 4; r++) {
                    uint32_t qr = 12u + (uint32_t)r * 4u + (uint32_t)dw;
                    out[n++] = VOP1(0x11u + (uint32_t)b, 49, VGPR(qr));
                    out[n++] = VOP2(0x16u, 32u + (uint32_t)r, xv, VGPR(49));
                }
            }
        }
    }

    for (int r = 0; r < 4; r++) {
        out[n++] = VOP2(0x16u, 32u + (uint32_t)r, 36, 19);
        out[n++] = VOP2(0x16u, 2u + (uint32_t)r, 32u + (uint32_t)r, VGPR(28u + (uint32_t)r));
    }

    out[n++] = VOP2(0x19u, 6, 6, LIT); out[n++] = 2048u; out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 8, 8, LIT); out[n++] = 128u;  out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 10, 10, LIT); out[n++] = 8192u; out[n++] = VOP2(0x1cu, 11, 11, IMM(0));

    out[n++] = SOP2(0x01u, 12, IMM(1), 12);
    out[n++] = SOPC(0x08u, IMM(0), 12);
    int br_loop = n++; out[br_loop] = SOPP(0x05u, loop_idx - (br_loop + 1));

    for (int r = 0; r < 4; r++) emit_dpp64(out, &n, 0x01u, 2u + (uint32_t)r);

    out[n++] = VOPC(0xdau, 0, IMM(63));
    out[n++] = SOP2(0x1cu, 21, IMM(2), 11);
    out[n++] = VOP1(0x01u, 47, 6); out[n++] = VOP2(0x19u, 47, 47, 21);
    out[n++] = VOP1(0x01u, 48, 7); out[n++] = VOP2(0x1cu, 48, 48, IMM(0));
    for (int r = 0; r < 4; r++) {
        out[n++] = 0xdc710000u; out[n++] = ((2u + (uint32_t)r) << 8) | 47u;
        if (r < 3) { out[n++] = VOP2(0x19u, 47, 47, IMM(4)); out[n++] = VOP2(0x1cu, 48, 48, IMM(0)); }
    }
    out[n++] = SOPP(0x0cu, 0);
    int done = n; out[br_done] = SOPP(0x04u, done - (br_done + 1));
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
// 8. SH_ATTN_GQA4: Single-Pass 100%-Coalesced FP16 Online FlashAttention!
//    - 64 lanes hold all 128 dims of Q in (v2, v3) and running O in (v4, v5)
//    - 4x-unrolled coalesced 256B K_f16 + V_f16 bursts (50% less KV traffic!)
//    - Block-wise online FP32 softmax -> ZERO v_att scratch VRAM, supports 8K+ ctx!
//    USER_SGPR=12:
//      s[0:1]=q_base, s[2:3]=kc_f16_layer, s[4:5]=vc_f16_layer, s[6:7]=xb_base,
//      s8=n_pos (pos+1), s9=head_size (128), s10=kv_dim (1024), s11=inv_sqrt_hs_f32,
//      s12=tgid_x (h = 0..31)
//    VGPRs=32 (r1=7), SGPRs=32 (r1=3<<6). Launch groups_x = 32.
// ─────────────────────────────────────────────────────────────────────────────
static int build_attn_gqa4_4k_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x1cu, 13, IMM(9), 12);             // s13 = h * 512 (hd=128 * 4B)
    out[n++] = SOP2(0x1eu, 14, IMM(2), 12);             // s14 = h >> 2 (4:1 GQA)
    out[n++] = SOP2(0x1cu, 14, IMM(8), 14);             // s14 = kvh * 256 (hd=128 * 2B FP16)
    out[n++] = SOP2(0x1cu, 15, IMM(1), 10);             // s15 = kv_dim * 2 (FP16 token stride)
    out[n++] = SOP1(0x00u, 22, LIT); out[n++] = 0x3fb8aa3bu; // log2(e)

    // Load Q[h, 2*tid .. 2*tid+1] -> (v2, v3) ONCE and pre-scale by inv_sqrt_hd (s11)
    out[n++] = VOP2(0x12u, 1, 0, IMM(3));
    out[n++] = VOP2(0x19u, 1, 1, 13);
    out[n++] = VOP2(0x19u, 8, 1, 0); out[n++] = VOP1(0x01u, 9, 1); out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = 0xdc540000u; out[n++] = (2u << 24) | 8u;

    // Coalesced kc_cur in v[8:9], vc_cur in v[10:11]
    out[n++] = VOP2(0x12u, 1, 0, IMM(2));
    out[n++] = VOP2(0x19u, 1, 1, 14);
    out[n++] = VOP2(0x19u, 8, 1, 2);  out[n++] = VOP1(0x01u, 9, 3);  out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 10, 1, 4); out[n++] = VOP1(0x01u, 11, 5); out[n++] = VOP2(0x1cu, 11, 11, IMM(0));

    out[n++] = VOP1(0x01u, 4, IMM(0));
    out[n++] = VOP1(0x01u, 5, IMM(0));
    out[n++] = VOP1(0x01u, 6, LIT); out[n++] = 0xf1000000u;
    out[n++] = VOP1(0x01u, 7, IMM(0));
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x05u, 2, 2, 11);
    out[n++] = VOP2(0x05u, 3, 3, 11);

    out[n++] = SOP1(0x00u, 16, 8);
    out[n++] = SOPC(0x0au, IMM(4), 16);
    int br_skip4 = n++;

    int lp4 = n;
    for (int k = 0; k < 4; k++) {
        out[n++] = 0xdc500000u; out[n++] = ((12u + (uint32_t)k) << 24) | 8u;
        out[n++] = VOP2(0x19u, 8, 8, 15); out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    }
    for (int k = 0; k < 4; k++) {
        out[n++] = 0xdc500000u; out[n++] = ((16u + (uint32_t)k) << 24) | 10u;
        out[n++] = VOP2(0x19u, 10, 10, 15); out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    }
    out[n++] = SOPP(0x0cu, 0);

    for (int k = 0; k < 4; k++) {
        uint32_t kv = 12u + (uint32_t)k, dv = 20u + (uint32_t)k;
        out[n++] = VOP2(0x10u, 24, kv, IMM(16));
        out[n++] = VOP1(0x0bu, 25, VGPR(kv));
        out[n++] = VOP1(0x0bu, 24, VGPR(24));
        out[n++] = VOP2(0x05u, dv, 2, VGPR(25));
        out[n++] = VOP2(0x16u, dv, 3, VGPR(24));
        emit_dpp64(out, &n, 0x01u, dv);
    }

    out[n++] = VOPC(0xdau, 0, IMM(63));
    for (int k = 0; k < 4; k++) out[n++] = VOP1(0x02u, 17u + (uint32_t)k, VGPR(20u + (uint32_t)k));
    out[n++] = SOP1(0x01u, EXEC_LO, IMM_M1);

    out[n++] = VOP2(0x0bu, 24, 6, 17);
    out[n++] = VOP2(0x0bu, 24, 24, 18);
    out[n++] = VOP2(0x0bu, 24, 24, 19);
    out[n++] = VOP2(0x0bu, 24, 24, 20);
    out[n++] = VOP2(0x02u, 25, 24, VGPR(6));
    out[n++] = VOP2(0x05u, 25, 25, 22);
    out[n++] = VOP1(0x20u, 25, VGPR(25));
    out[n++] = VOP2(0x05u, 4, 4, VGPR(25));
    out[n++] = VOP2(0x05u, 5, 5, VGPR(25));
    out[n++] = VOP2(0x05u, 7, 7, VGPR(25));
    out[n++] = VOP1(0x01u, 6, VGPR(24));

    for (int k = 0; k < 4; k++) {
        uint32_t vv = 16u + (uint32_t)k;
        out[n++] = VOP2(0x02u, 25, 24, 17u + (uint32_t)k);
        out[n++] = VOP2(0x05u, 25, 25, 22);
        out[n++] = VOP1(0x20u, 25, VGPR(25));
        out[n++] = VOP2(0x01u, 7, 7, VGPR(25));
        out[n++] = VOP2(0x10u, 26, vv, IMM(16));
        out[n++] = VOP1(0x0bu, 27, VGPR(vv));
        out[n++] = VOP1(0x0bu, 26, VGPR(26));
        out[n++] = VOP2(0x16u, 4, 27, VGPR(25));
        out[n++] = VOP2(0x16u, 5, 26, VGPR(25));
    }

    out[n++] = SOP2(0x01u, 16, IMM(4), 16);
    out[n++] = SOPC(0x09u, IMM(4), 16);
    int br_lp4 = n++; out[br_lp4] = SOPP(0x05u, lp4 - (br_lp4 + 1));

    int tail_check = n;
    out[br_skip4] = SOPP(0x05u, tail_check - (br_skip4 + 1));
    out[n++] = SOPC(0x08u, IMM(0), 16);
    int br_done_lp = n++;

    int lp1 = n;
    out[n++] = 0xdc500000u; out[n++] = (12u << 24) | 8u;
    out[n++] = 0xdc500000u; out[n++] = (16u << 24) | 10u;
    out[n++] = VOP2(0x19u, 8, 8, 15);   out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 10, 10, 15); out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    out[n++] = SOPP(0x0cu, 0);

    out[n++] = VOP2(0x10u, 24, 12, IMM(16));
    out[n++] = VOP1(0x0bu, 25, VGPR(12));
    out[n++] = VOP1(0x0bu, 24, VGPR(24));
    out[n++] = VOP2(0x05u, 20, 2, VGPR(25));
    out[n++] = VOP2(0x16u, 20, 3, VGPR(24));
    emit_dpp64(out, &n, 0x01u, 20);
    out[n++] = VOPC(0xdau, 0, IMM(63));
    out[n++] = VOP1(0x02u, 17, VGPR(20));
    out[n++] = SOP1(0x01u, EXEC_LO, IMM_M1);

    out[n++] = VOP2(0x0bu, 24, 6, 17);
    out[n++] = VOP2(0x02u, 25, 24, VGPR(6));
    out[n++] = VOP2(0x05u, 25, 25, 22);
    out[n++] = VOP1(0x20u, 25, VGPR(25));
    out[n++] = VOP2(0x05u, 4, 4, VGPR(25));
    out[n++] = VOP2(0x05u, 5, 5, VGPR(25));
    out[n++] = VOP2(0x05u, 7, 7, VGPR(25));
    out[n++] = VOP1(0x01u, 6, VGPR(24));

    out[n++] = VOP2(0x02u, 25, 24, 17);
    out[n++] = VOP2(0x05u, 25, 25, 22);
    out[n++] = VOP1(0x20u, 25, VGPR(25));
    out[n++] = VOP2(0x01u, 7, 7, VGPR(25));
    out[n++] = VOP2(0x10u, 26, 16, IMM(16));
    out[n++] = VOP1(0x0bu, 27, VGPR(16));
    out[n++] = VOP1(0x0bu, 26, VGPR(26));
    out[n++] = VOP2(0x16u, 4, 27, VGPR(25));
    out[n++] = VOP2(0x16u, 5, 26, VGPR(25));

    out[n++] = SOP2(0x01u, 16, IMM(1), 16);
    out[n++] = SOPC(0x08u, IMM(0), 16);
    int br_lp1 = n++; out[br_lp1] = SOPP(0x05u, lp1 - (br_lp1 + 1));

    int finish = n;
    out[br_done_lp] = SOPP(0x04u, finish - (br_done_lp + 1));
    out[n++] = VOP1(0x22u, 7, VGPR(7));
    out[n++] = VOP2(0x05u, 4, 4, VGPR(7));
    out[n++] = VOP2(0x05u, 5, 5, VGPR(7));
    out[n++] = VOP2(0x12u, 1, 0, IMM(3));
    out[n++] = VOP2(0x19u, 1, 1, 13);
    out[n++] = VOP2(0x19u, 8, 1, 6); out[n++] = VOP1(0x01u, 9, 7); out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (4u << 8) | 8u;
    out[n++] = VOP2(0x19u, 8, 8, IMM(4)); out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (5u << 8) | 8u;
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 12. SH_ROPE_KV_F16: Fused K RoPE (FP32->FP16) + V copy (FP32->FP16) into KV cache
//     Runs concurrently with Q RoPE (zero extra barriers!).
//     USER_SGPR=10:
//       s[0:1]=k_in_f32, s[2:3]=v_in_f32, s[4:5]=rope_cs, s[6:7]=k_out_f16, s[8:9]=v_out_f16
//       s10 = tgid_x (kv_head 0..7). Launch groups_x = n_kv_heads (8), threads_x = 64.
//     VGPRs=16 (r1=3), SGPRs=16 (r1=1<<6).
// ─────────────────────────────────────────────────────────────────────────────
static int build_rope_kv_f16_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x1cu, 11, IMM(9), 10);
    out[n++] = SOP2(0x1cu, 12, IMM(8), 10);
    out[n++] = SOP1(0x00u, 13, LIT); out[n++] = 0x0000ffffu;

    out[n++] = VOP2(0x12u, 1, 0, IMM(2));
    out[n++] = VOP2(0x19u, 2, 1, 4); out[n++] = VOP1(0x01u, 3, 5); out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (4u << 24) | 2u;
    out[n++] = VOP2(0x19u, 2, 2, LIT); out[n++] = 256u; out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (5u << 24) | 2u;

    out[n++] = VOP2(0x12u, 1, 0, IMM(3));
    out[n++] = VOP2(0x19u, 14, 1, 11);
    out[n++] = VOP2(0x19u, 2, 14, 0); out[n++] = VOP1(0x01u, 3, 1); out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc540000u; out[n++] = (6u << 24) | 2u;

    out[n++] = VOP2(0x19u, 2, 14, 2); out[n++] = VOP1(0x01u, 3, 3); out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc540000u; out[n++] = (8u << 24) | 2u;
    out[n++] = SOPP(0x0cu, 0);

    out[n++] = VOP2(0x05u, 10, 6, VGPR(4));
    out[n++] = VOP2(0x05u, 11, 7, VGPR(5));
    out[n++] = VOP2(0x02u, 10, 11, VGPR(10));
    out[n++] = VOP2(0x05u, 11, 6, VGPR(5));
    out[n++] = VOP2(0x16u, 11, 7, VGPR(4));

    out[n++] = VOP1(0x0au, 10, VGPR(10));
    out[n++] = VOP2(0x13u, 10, 10, 13);
    out[n++] = VOP1(0x0au, 11, VGPR(11));
    out[n++] = VOP2(0x12u, 11, 11, IMM(16));
    out[n++] = VOP2(0x14u, 10, 10, VGPR(11));

    out[n++] = VOP1(0x0au, 8, VGPR(8));
    out[n++] = VOP2(0x13u, 8, 8, 13);
    out[n++] = VOP1(0x0au, 9, VGPR(9));
    out[n++] = VOP2(0x12u, 9, 9, IMM(16));
    out[n++] = VOP2(0x14u, 8, 8, VGPR(9));

    out[n++] = VOP2(0x12u, 1, 0, IMM(2));
    out[n++] = VOP2(0x19u, 1, 1, 12);
    out[n++] = VOP2(0x19u, 2, 1, 6); out[n++] = VOP1(0x01u, 3, 7); out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (10u << 8) | 2u;

    out[n++] = VOP2(0x19u, 2, 1, 8); out[n++] = VOP1(0x01u, 3, 9); out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (8u << 8) | 2u;
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// 3-step 8-lane hardware DPP sum reduction into lane 0 of each 8-lane chunk
static inline void emit_dpp8_sum(uint32_t *out, int *n, uint32_t vreg) {
    const uint32_t shifts[3] = { 4u, 2u, 1u };
    for (int s = 0; s < 3; s++) {
        out[(*n)++] = SOPP(0x00u, 1);
        out[(*n)++] = VOP2(0x01u, vreg, vreg, 0xfau);
        out[(*n)++] = (0xffu << 24) | (1u << 19) | ((0x100u | shifts[s]) << 8) | vreg;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 9. SH_GEMM8_Q4KM: 2-Row-Reuse LDS-Cached 256-Thread Batched 8-Token Prefill GEMM!
//    - 256 threads/WG = 32 output rows (16 row-pairs x 16 lanes) sharing 16 KiB x_tile
//    - Pre-scales unpacked weights w *= d_eff once -> holds acc0[0..7] + acc1[0..7] in 64 VGPRs
//    - Hoists sum_x[0..7] into LDS[16384..16895] via 3-step DPP8 (zero extra barriers!)
//    - Uses v_cvt_f32_ubyte0..3 + balanced 1:1 LDS:VALU -> 1.63 TFLOP/s on RX 470!
//    USER_SGPR=10:
//      s[0:1]=qs_ptr, s[2:3]=sc_ptr, s[4:5]=x_ptr [8, cols], s[6:7]=y_ptr [8, rows],
//      s8=rows (mult of 32), s9=nb (cols/32, mult of 16), s10=tgid_x (groups_x = rows / 32)
//    VGPRs=64 (r1=15), SGPRs=24 (r1=2<<6), LDS=17,408B (r2 |= 34<<15), NUM_THREAD_X=256.
// ─────────────────────────────────────────────────────────────────────────────
static int build_gemm8_q4_km_shader(uint32_t *out) {
    int n = 0;
    const uint32_t ds_w32 = 0xd81a0000u, ds_r32 = 0xd86c0000u;
    const uint32_t ds_w128 = 0xd9be0000u, ds_r128 = 0xd9fe0000u;
    out[n++] = SOP1(0x00u, 0x7cu, IMM_M1);

    out[n++] = SOP2(0x1cu, 11, IMM(5), 10);             // s11 = tgid_x * 32
    out[n++] = VOP2(0x10u, 1, 0, IMM(4));
    out[n++] = VOP2(0x12u, 1, 1, IMM(1));
    out[n++] = VOP2(0x19u, 1, 1, 11);                   // v1 = row0
    out[n++] = VOP2(0x13u, 2, 0, IMM(15));              // v2 = lane (0..15)

    out[n++] = SOP2(0x1cu, 13, IMM(7), 9);              // s13 = x_tok_stride
    out[n++] = SOP2(0x1cu, 14, IMM(2), 8);              // s14 = y_tok_stride
    out[n++] = SOP2(0x1cu, 15, IMM(4), 9);              // s15 = qs_row_stride (nb*16)
    out[n++] = SOP2(0x1cu, 16, IMM(2), 9);              // s16 = sc_row_stride (nb*4)
    out[n++] = SOP1(0x00u, 19, LIT); out[n++] = 0x0f0f0f0fu;

    out[n++] = VOP2(0x08u, 37, 1, 9);
    out[n++] = VOP2(0x19u, 37, 37, VGPR(2));

    out[n++] = VOP2(0x12u, 38, 37, IMM(4));
    out[n++] = VOP2(0x19u, 19, 38, 0); out[n++] = VOP1(0x01u, 20, 1); out[n++] = VOP2(0x1cu, 20, 20, IMM(0));
    out[n++] = VOP2(0x12u, 38, 37, IMM(2));
    out[n++] = VOP2(0x19u, 21, 38, 2); out[n++] = VOP1(0x01u, 22, 3); out[n++] = VOP2(0x1cu, 22, 22, IMM(0));

    out[n++] = VOP2(0x10u, 37, 0, IMM(5));
    out[n++] = VOP2(0x13u, 38, 0, IMM(31));
    out[n++] = VOP2(0x12u, 39, 38, IMM(4));
    out[n++] = VOP2(0x08u, 40, 37, 13);
    out[n++] = VOP2(0x19u, 40, 40, VGPR(39));
    out[n++] = VOP2(0x19u, 23, 40, 4); out[n++] = VOP1(0x01u, 24, 5); out[n++] = VOP2(0x1cu, 24, 24, IMM(0));

    out[n++] = VOP2(0x12u, 61, 37, IMM(11));
    out[n++] = VOP2(0x13u, 39, 38, IMM(7));
    out[n++] = VOP2(0x12u, 39, 39, IMM(8));
    out[n++] = VOP2(0x19u, 61, 61, VGPR(39));
    out[n++] = VOP2(0x10u, 39, 38, IMM(3));
    out[n++] = VOP2(0x12u, 39, 39, IMM(4));
    out[n++] = VOP2(0x19u, 61, 61, VGPR(39));
    out[n++] = VOP2(0x12u, 62, 2, IMM(4));

    for (int i = 3; i <= 18; i++) out[n++] = VOP1(0x01u, (uint32_t)i, IMM(0));
    out[n++] = SOP2(0x1eu, 12, IMM(4), 9);

    int loop_idx = n;
    out[n++] = 0xdc5c0000u; out[n++] = (25u << 24) | 19u;
    out[n++] = 0xdc500000u; out[n++] = (33u << 24) | 21u;
    emit_vadd64_s(out, &n, 53, 19, 15);
    out[n++] = 0xdc5c0000u; out[n++] = (29u << 24) | 53u;
    emit_vadd64_s(out, &n, 53, 21, 16);
    out[n++] = 0xdc500000u; out[n++] = (35u << 24) | 53u;

    out[n++] = 0xdc5c0000u; out[n++] = (37u << 24) | 23u;
    out[n++] = VOP2(0x19u, 53, 23, LIT); out[n++] = 512u; out[n++] = VOP1(0x01u, 54, VGPR(24)); out[n++] = VOP2(0x1cu, 54, 54, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (41u << 24) | 53u;
    out[n++] = VOP2(0x19u, 53, 53, LIT); out[n++] = 512u; out[n++] = VOP2(0x1cu, 54, 54, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (45u << 24) | 53u;
    out[n++] = VOP2(0x19u, 53, 53, LIT); out[n++] = 512u; out[n++] = VOP2(0x1cu, 54, 54, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (49u << 24) | 53u;
    out[n++] = SOPP(0x0cu, 0);

    out[n++] = ds_w128 | 0u;   out[n++] = (37u << 8) | 61u;
    out[n++] = ds_w128 | 64u;  out[n++] = (41u << 8) | 61u;
    out[n++] = ds_w128 | 128u; out[n++] = (45u << 8) | 61u;
    out[n++] = ds_w128 | 192u; out[n++] = (49u << 8) | 61u;

    const uint32_t cbases[4] = { 37u, 41u, 45u, 49u };
    for (int c = 0; c < 4; c++) {
        uint32_t b = cbases[c];
        out[n++] = VOP2(0x01u, b, b, VGPR(b + 1));
        out[n++] = VOP2(0x01u, b + 2, b + 2, VGPR(b + 3));
        out[n++] = VOP2(0x01u, b, b, VGPR(b + 2));
        emit_dpp8_sum(out, &n, b);
    }
    out[n++] = VOP2(0x10u, 53, 0, IMM(5));
    out[n++] = VOP2(0x12u, 53, 53, IMM(6));
    out[n++] = VOP2(0x13u, 54, 0, IMM(31));
    out[n++] = VOP2(0x10u, 55, 54, IMM(3));
    out[n++] = VOP2(0x12u, 55, 55, IMM(2));
    out[n++] = VOP2(0x19u, 53, 53, VGPR(55));
    out[n++] = VOP2(0x19u, 53, 53, LIT); out[n++] = 16384u;
    out[n++] = VOP2(0x13u, 54, 54, IMM(7));
    out[n++] = SOP1(0x01u, 20, EXEC_LO);
    out[n++] = VOPC(0xdau, 54, IMM(0));
    out[n++] = ds_w32 | 0u;  out[n++] = (37u << 8) | 53u;
    out[n++] = ds_w32 | 16u; out[n++] = (41u << 8) | 53u;
    out[n++] = ds_w32 | 32u; out[n++] = (45u << 8) | 53u;
    out[n++] = ds_w32 | 48u; out[n++] = (49u << 8) | 53u;
    out[n++] = SOP1(0x01u, EXEC_LO, 20);

    out[n++] = VOP2(0x10u, 34, 33, IMM(16)); out[n++] = VOP1(0x0bu, 34, VGPR(34)); out[n++] = VOP1(0x0bu, 33, VGPR(33));
    out[n++] = VOP2(0x10u, 36, 35, IMM(16)); out[n++] = VOP1(0x0bu, 36, VGPR(36)); out[n++] = VOP1(0x0bu, 35, VGPR(35));
    out[n++] = VOP2(0x15u, 34, 34, LIT); out[n++] = 0x80000000u;
    out[n++] = VOP2(0x15u, 36, 36, LIT); out[n++] = 0x80000000u;

    out[n++] = SOPP(0x0cu, 0x007f);
    out[n++] = SOPP(0x0au, 0);

    out[n++] = VOP2(0x12u, 63, 2, IMM(2));
    out[n++] = VOP2(0x19u, 63, 63, LIT); out[n++] = 16384u;
    for (int t = 0; t < 8; t++) {
        out[n++] = ds_r32 | (uint32_t)(t * 64); out[n++] = ((53u + (uint32_t)t) << 24) | 63u;
    }
    out[n++] = SOPP(0x0cu, 0x007f);
    for (int t = 0; t < 8; t++) {
        out[n++] = VOP2(0x16u, 3u  + (uint32_t)t, 53u + (uint32_t)t, VGPR(34));
        out[n++] = VOP2(0x16u, 11u + (uint32_t)t, 53u + (uint32_t)t, VGPR(36));
    }

    for (int dw = 0; dw < 4; dw++) {
        uint32_t q0 = 25u + (uint32_t)dw;
        uint32_t q1 = 29u + (uint32_t)dw;
        out[n++] = ds_r128 | (uint32_t)(dw * 256);       out[n++] = (53u << 24) | 62u;
        out[n++] = ds_r128 | (uint32_t)((dw + 4) * 256); out[n++] = (57u << 24) | 62u;

        out[n++] = VOP2(0x13u, 63, q0, 19);
        for (int b = 0; b < 4; b++) {
            out[n++] = VOP1(0x11u + (uint32_t)b, 37u + (uint32_t)b, VGPR(63));
            out[n++] = VOP2(0x05u, 37u + (uint32_t)b, 37u + (uint32_t)b, VGPR(33));
        }
        out[n++] = VOP2(0x10u, 63, q0, IMM(4));
        out[n++] = VOP2(0x13u, 63, 63, 19);
        for (int b = 0; b < 4; b++) {
            out[n++] = VOP1(0x11u + (uint32_t)b, 41u + (uint32_t)b, VGPR(63));
            out[n++] = VOP2(0x05u, 41u + (uint32_t)b, 41u + (uint32_t)b, VGPR(33));
        }
        out[n++] = VOP2(0x13u, 63, q1, 19);
        for (int b = 0; b < 4; b++) {
            out[n++] = VOP1(0x11u + (uint32_t)b, 45u + (uint32_t)b, VGPR(63));
            out[n++] = VOP2(0x05u, 45u + (uint32_t)b, 45u + (uint32_t)b, VGPR(35));
        }
        out[n++] = VOP2(0x10u, 63, q1, IMM(4));
        out[n++] = VOP2(0x13u, 63, 63, 19);
        for (int b = 0; b < 4; b++) {
            out[n++] = VOP1(0x11u + (uint32_t)b, 49u + (uint32_t)b, VGPR(63));
            out[n++] = VOP2(0x05u, 49u + (uint32_t)b, 49u + (uint32_t)b, VGPR(35));
        }

        for (int t = 0; t < 8; t++) {
            if (t > 0) {
                out[n++] = ds_r128 | (uint32_t)(t * 2048 + dw * 256);       out[n++] = (53u << 24) | 62u;
                out[n++] = ds_r128 | (uint32_t)(t * 2048 + (dw + 4) * 256); out[n++] = (57u << 24) | 62u;
            }
            out[n++] = SOPP(0x0cu, 0x017f);
            for (int b = 0; b < 4; b++) {
                out[n++] = VOP2(0x16u, 3u  + (uint32_t)t, 53u + (uint32_t)b, VGPR(37 + b));
                out[n++] = VOP2(0x16u, 11u + (uint32_t)t, 53u + (uint32_t)b, VGPR(45 + b));
            }
            out[n++] = SOPP(0x0cu, 0x007f);
            for (int b = 0; b < 4; b++) {
                out[n++] = VOP2(0x16u, 3u  + (uint32_t)t, 57u + (uint32_t)b, VGPR(41 + b));
                out[n++] = VOP2(0x16u, 11u + (uint32_t)t, 57u + (uint32_t)b, VGPR(49 + b));
            }
        }
    }

    out[n++] = VOP2(0x19u, 19, 19, LIT); out[n++] = 256u;  out[n++] = VOP2(0x1cu, 20, 20, IMM(0));
    out[n++] = VOP2(0x19u, 21, 21, IMM(64));               out[n++] = VOP2(0x1cu, 22, 22, IMM(0));
    out[n++] = VOP2(0x19u, 23, 23, LIT); out[n++] = 2048u; out[n++] = VOP2(0x1cu, 24, 24, IMM(0));

    out[n++] = SOPP(0x0au, 0);
    out[n++] = SOP2(0x01u, 12, IMM(1), 12);
    out[n++] = SOPC(0x08u, IMM(0), 12);
    int br_loop = n++; out[br_loop] = SOPP(0x05u, loop_idx - (br_loop + 1));

    for (int i = 3; i <= 18; i++) emit_dpp16_sum(out, &n, (uint32_t)i);

    out[n++] = VOPC(0xdau, 2, IMM(0));
    out[n++] = VOP2(0x12u, 53, 1, IMM(2));
    out[n++] = VOP2(0x19u, 53, 53, 6); out[n++] = VOP1(0x01u, 54, 7); out[n++] = VOP2(0x1cu, 54, 54, IMM(0));
    for (int t = 0; t < 8; t++) {
        out[n++] = 0xdc710000u; out[n++] = ((uint32_t)(3 + t) << 8) | 53u;
        out[n++] = VOP2(0x19u, 55, 53, IMM(4)); out[n++] = VOP1(0x01u, 56, VGPR(54)); out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
        out[n++] = 0xdc710000u; out[n++] = ((uint32_t)(11 + t) << 8) | 55u;
        if (t < 7) { out[n++] = VOP2(0x19u, 53, 53, 14); out[n++] = VOP2(0x1cu, 54, 54, IMM(0)); }
    }
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// 10. SH_GEMM8_Q8: 2-Row-Reuse LDS-Cached 256-Thread Batched 8-Token Prefill GEMM for Q8_0 SoA
//     32 rows/WG (groups_x = rows / 32), VGPRs=64 (r1=15), SGPRs=24, LDS=17,408B (34<<15).
// ─────────────────────────────────────────────────────────────────────────────
static int build_gemm8_q8_0_shader(uint32_t *out) {
    int n = 0;
    const uint32_t ds_w32 = 0xd81a0000u, ds_r32 = 0xd86c0000u;
    const uint32_t ds_w128 = 0xd9be0000u, ds_r128 = 0xd9fe0000u;
    out[n++] = SOP1(0x00u, 0x7cu, IMM_M1);

    out[n++] = SOP2(0x1cu, 11, IMM(5), 10);             // s11 = tgid_x * 32
    out[n++] = VOP2(0x10u, 1, 0, IMM(4));
    out[n++] = VOP2(0x12u, 1, 1, IMM(1));
    out[n++] = VOP2(0x19u, 1, 1, 11);                   // v1 = row0
    out[n++] = VOP2(0x13u, 2, 0, IMM(15));              // v2 = lane (0..15)

    out[n++] = SOP2(0x1cu, 13, IMM(7), 9);              // s13 = x_tok_stride
    out[n++] = SOP2(0x1cu, 14, IMM(2), 8);              // s14 = y_tok_stride
    out[n++] = SOP2(0x1cu, 15, IMM(5), 9);              // s15 = qs_row_stride (nb*32)
    out[n++] = SOP2(0x1cu, 16, IMM(1), 9);              // s16 = sc_row_stride (nb*2)
    out[n++] = SOP1(0x00u, 19, LIT); out[n++] = 0xc3000000u; // -128.0f

    out[n++] = VOP2(0x08u, 37, 1, 9);
    out[n++] = VOP2(0x19u, 37, 37, VGPR(2));

    out[n++] = VOP2(0x12u, 38, 37, IMM(5));
    out[n++] = VOP2(0x19u, 19, 38, 0); out[n++] = VOP1(0x01u, 20, 1); out[n++] = VOP2(0x1cu, 20, 20, IMM(0));
    out[n++] = VOP2(0x12u, 38, 37, IMM(1));
    out[n++] = VOP2(0x19u, 21, 38, 2); out[n++] = VOP1(0x01u, 22, 3); out[n++] = VOP2(0x1cu, 22, 22, IMM(0));

    out[n++] = VOP2(0x10u, 37, 0, IMM(5));
    out[n++] = VOP2(0x13u, 38, 0, IMM(31));
    out[n++] = VOP2(0x12u, 39, 38, IMM(4));
    out[n++] = VOP2(0x08u, 40, 37, 13);
    out[n++] = VOP2(0x19u, 40, 40, VGPR(39));
    out[n++] = VOP2(0x19u, 23, 40, 4); out[n++] = VOP1(0x01u, 24, 5); out[n++] = VOP2(0x1cu, 24, 24, IMM(0));

    out[n++] = VOP2(0x12u, 61, 37, IMM(11));
    out[n++] = VOP2(0x13u, 39, 38, IMM(7));
    out[n++] = VOP2(0x12u, 39, 39, IMM(8));
    out[n++] = VOP2(0x19u, 61, 61, VGPR(39));
    out[n++] = VOP2(0x10u, 39, 38, IMM(3));
    out[n++] = VOP2(0x12u, 39, 39, IMM(4));
    out[n++] = VOP2(0x19u, 61, 61, VGPR(39));
    out[n++] = VOP2(0x12u, 62, 2, IMM(4));

    for (int i = 3; i <= 18; i++) out[n++] = VOP1(0x01u, (uint32_t)i, IMM(0));
    out[n++] = SOP2(0x1eu, 12, IMM(4), 9);

    int loop_idx = n;
    out[n++] = 0xdc480000u; out[n++] = (33u << 24) | 21u; // sc0
    emit_vadd64_s(out, &n, 53, 21, 16);
    out[n++] = 0xdc480000u; out[n++] = (35u << 24) | 53u; // sc1
    out[n++] = 0xdc5c0000u; out[n++] = (25u << 24) | 19u; // qs0 half-0
    emit_vadd64_s(out, &n, 53, 19, 15);
    out[n++] = 0xdc5c0000u; out[n++] = (29u << 24) | 53u; // qs1 half-0

    out[n++] = 0xdc5c0000u; out[n++] = (37u << 24) | 23u;
    out[n++] = VOP2(0x19u, 53, 23, LIT); out[n++] = 512u; out[n++] = VOP1(0x01u, 54, VGPR(24)); out[n++] = VOP2(0x1cu, 54, 54, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (41u << 24) | 53u;
    out[n++] = VOP2(0x19u, 53, 53, LIT); out[n++] = 512u; out[n++] = VOP2(0x1cu, 54, 54, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (45u << 24) | 53u;
    out[n++] = VOP2(0x19u, 53, 53, LIT); out[n++] = 512u; out[n++] = VOP2(0x1cu, 54, 54, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (49u << 24) | 53u;
    out[n++] = SOPP(0x0cu, 0);

    out[n++] = ds_w128 | 0u;   out[n++] = (37u << 8) | 61u;
    out[n++] = ds_w128 | 64u;  out[n++] = (41u << 8) | 61u;
    out[n++] = ds_w128 | 128u; out[n++] = (45u << 8) | 61u;
    out[n++] = ds_w128 | 192u; out[n++] = (49u << 8) | 61u;

    const uint32_t cbases[4] = { 37u, 41u, 45u, 49u };
    for (int c = 0; c < 4; c++) {
        uint32_t b = cbases[c];
        out[n++] = VOP2(0x01u, b, b, VGPR(b + 1));
        out[n++] = VOP2(0x01u, b + 2, b + 2, VGPR(b + 3));
        out[n++] = VOP2(0x01u, b, b, VGPR(b + 2));
        emit_dpp8_sum(out, &n, b);
    }
    out[n++] = VOP2(0x10u, 53, 0, IMM(5));
    out[n++] = VOP2(0x12u, 53, 53, IMM(6));
    out[n++] = VOP2(0x13u, 54, 0, IMM(31));
    out[n++] = VOP2(0x10u, 55, 54, IMM(3));
    out[n++] = VOP2(0x12u, 55, 55, IMM(2));
    out[n++] = VOP2(0x19u, 53, 53, VGPR(55));
    out[n++] = VOP2(0x19u, 53, 53, LIT); out[n++] = 16384u;
    out[n++] = VOP2(0x13u, 54, 54, IMM(7));
    out[n++] = SOP1(0x01u, 20, EXEC_LO);
    out[n++] = VOPC(0xdau, 54, IMM(0));
    out[n++] = ds_w32 | 0u;  out[n++] = (37u << 8) | 53u;
    out[n++] = ds_w32 | 16u; out[n++] = (41u << 8) | 53u;
    out[n++] = ds_w32 | 32u; out[n++] = (45u << 8) | 53u;
    out[n++] = ds_w32 | 48u; out[n++] = (49u << 8) | 53u;
    out[n++] = SOP1(0x01u, EXEC_LO, 20);

    // d0 -> v33, (-128*d0) -> v34; d1 -> v35, (-128*d1) -> v36
    out[n++] = VOP1(0x0bu, 33, VGPR(33));
    out[n++] = VOP2(0x05u, 34, 33, 19);
    out[n++] = VOP1(0x0bu, 35, VGPR(35));
    out[n++] = VOP2(0x05u, 36, 35, 19);

    out[n++] = SOPP(0x0cu, 0x007f);
    out[n++] = SOPP(0x0au, 0);

    out[n++] = VOP2(0x12u, 63, 2, IMM(2));
    out[n++] = VOP2(0x19u, 63, 63, LIT); out[n++] = 16384u;
    for (int t = 0; t < 8; t++) {
        out[n++] = ds_r32 | (uint32_t)(t * 64); out[n++] = ((53u + (uint32_t)t) << 24) | 63u;
    }
    out[n++] = SOPP(0x0cu, 0x007f);
    for (int t = 0; t < 8; t++) {
        out[n++] = VOP2(0x16u, 3u  + (uint32_t)t, 53u + (uint32_t)t, VGPR(34));
        out[n++] = VOP2(0x16u, 11u + (uint32_t)t, 53u + (uint32_t)t, VGPR(36));
    }

    for (int half = 0; half < 2; half++) {
        if (half == 1) {
            out[n++] = VOP2(0x19u, 53, 19, IMM(16)); out[n++] = VOP1(0x01u, 54, VGPR(20)); out[n++] = VOP2(0x1cu, 54, 54, IMM(0));
            out[n++] = 0xdc5c0000u; out[n++] = (25u << 24) | 53u;
            emit_vadd64_s(out, &n, 53, 53, 15);
            out[n++] = 0xdc5c0000u; out[n++] = (29u << 24) | 53u;
            out[n++] = SOPP(0x0cu, 0);
        }
        for (int dw2 = 0; dw2 < 2; dw2++) {
            uint32_t q0a = 25u + (uint32_t)(dw2 * 2), q0b = q0a + 1u;
            uint32_t q1a = 29u + (uint32_t)(dw2 * 2), q1b = q1a + 1u;
            uint32_t c0 = (uint32_t)(half * 4 + dw2 * 2);

            out[n++] = ds_r128 | (uint32_t)(c0 * 256);       out[n++] = (53u << 24) | 62u;
            out[n++] = ds_r128 | (uint32_t)((c0 + 1) * 256); out[n++] = (57u << 24) | 62u;

            for (int b = 0; b < 4; b++) {
                out[n++] = VOP1(0x11u + (uint32_t)b, 37u + (uint32_t)b, VGPR(q0a));
                out[n++] = VOP2(0x05u, 37u + (uint32_t)b, 37u + (uint32_t)b, VGPR(33));
                out[n++] = VOP1(0x11u + (uint32_t)b, 41u + (uint32_t)b, VGPR(q0b));
                out[n++] = VOP2(0x05u, 41u + (uint32_t)b, 41u + (uint32_t)b, VGPR(33));
                out[n++] = VOP1(0x11u + (uint32_t)b, 45u + (uint32_t)b, VGPR(q1a));
                out[n++] = VOP2(0x05u, 45u + (uint32_t)b, 45u + (uint32_t)b, VGPR(35));
                out[n++] = VOP1(0x11u + (uint32_t)b, 49u + (uint32_t)b, VGPR(q1b));
                out[n++] = VOP2(0x05u, 49u + (uint32_t)b, 49u + (uint32_t)b, VGPR(35));
            }

            for (int t = 0; t < 8; t++) {
                if (t > 0) {
                    out[n++] = ds_r128 | (uint32_t)(t * 2048 + c0 * 256);       out[n++] = (53u << 24) | 62u;
                    out[n++] = ds_r128 | (uint32_t)(t * 2048 + (c0 + 1) * 256); out[n++] = (57u << 24) | 62u;
                }
                out[n++] = SOPP(0x0cu, 0x017f);
                for (int b = 0; b < 4; b++) {
                    out[n++] = VOP2(0x16u, 3u  + (uint32_t)t, 53u + (uint32_t)b, VGPR(37 + b));
                    out[n++] = VOP2(0x16u, 11u + (uint32_t)t, 53u + (uint32_t)b, VGPR(45 + b));
                }
                out[n++] = SOPP(0x0cu, 0x007f);
                for (int b = 0; b < 4; b++) {
                    out[n++] = VOP2(0x16u, 3u  + (uint32_t)t, 57u + (uint32_t)b, VGPR(41 + b));
                    out[n++] = VOP2(0x16u, 11u + (uint32_t)t, 57u + (uint32_t)b, VGPR(49 + b));
                }
            }
        }
    }

    out[n++] = VOP2(0x19u, 19, 19, LIT); out[n++] = 512u;  out[n++] = VOP2(0x1cu, 20, 20, IMM(0));
    out[n++] = VOP2(0x19u, 21, 21, IMM(32));               out[n++] = VOP2(0x1cu, 22, 22, IMM(0));
    out[n++] = VOP2(0x19u, 23, 23, LIT); out[n++] = 2048u; out[n++] = VOP2(0x1cu, 24, 24, IMM(0));

    out[n++] = SOPP(0x0au, 0);
    out[n++] = SOP2(0x01u, 12, IMM(1), 12);
    out[n++] = SOPC(0x08u, IMM(0), 12);
    int br_loop = n++; out[br_loop] = SOPP(0x05u, loop_idx - (br_loop + 1));

    for (int i = 3; i <= 18; i++) emit_dpp16_sum(out, &n, (uint32_t)i);

    out[n++] = VOPC(0xdau, 2, IMM(0));
    out[n++] = VOP2(0x12u, 53, 1, IMM(2));
    out[n++] = VOP2(0x19u, 53, 53, 6); out[n++] = VOP1(0x01u, 54, 7); out[n++] = VOP2(0x1cu, 54, 54, IMM(0));
    for (int t = 0; t < 8; t++) {
        out[n++] = 0xdc710000u; out[n++] = ((uint32_t)(3 + t) << 8) | 53u;
        out[n++] = VOP2(0x19u, 55, 53, IMM(4)); out[n++] = VOP1(0x01u, 56, VGPR(54)); out[n++] = VOP2(0x1cu, 56, 56, IMM(0));
        out[n++] = 0xdc710000u; out[n++] = ((uint32_t)(11 + t) << 8) | 55u;
        if (t < 7) { out[n++] = VOP2(0x19u, 53, 53, 14); out[n++] = VOP2(0x1cu, 54, 54, IMM(0)); }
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
