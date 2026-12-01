// vulcan-gcn3-kernels.h — Hand-assembled GCN3 (gfx803 / Polaris) compute kernels
// for full GPU-resident Llama / Qwen transformer inference (1 doorbell per token).
// Every instruction encoding is verified bit-for-bit against LLVM test/MC/AMDGPU/gfx8_asm_*.s.
#pragma once
#include <stdint.h>

// ─── Verified GCN3 (gfx803 / VI) ISA Encoders ────────────────────────────────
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

#define IMM(k)   (0x80u + (uint32_t)(k))   // inline int 0..64
#define IMM_M1   0xc1u                     // inline int -1
#define VGPR(n)  (0x100u + (uint32_t)(n))
#define LIT      0xffu
#define EXEC_LO  0x7eu

// Helper: emit 6-step 64-lane hardware DPP reduction into lane 63 (op=0x01 add_f32, 0x0b max_f32)
static inline void emit_dpp64_reduce(uint32_t *out, int *n, uint32_t vop2_op, uint32_t vreg) {
    const uint32_t steps[6][2] = {
        { 0x111u, 0xffu }, // row_shr:1,    row_mask:0xf, bank_mask:0xf
        { 0x112u, 0xffu }, // row_shr:2,    row_mask:0xf, bank_mask:0xf
        { 0x114u, 0xffu }, // row_shr:4,    row_mask:0xf, bank_mask:0xf
        { 0x118u, 0xffu }, // row_shr:8,    row_mask:0xf, bank_mask:0xf
        { 0x142u, 0xafu }, // row_bcast:15, row_mask:0xa, bank_mask:0xf
        { 0x143u, 0xcfu }, // row_bcast:31, row_mask:0xc, bank_mask:0xf
    };
    for (int i = 0; i < 6; i++) {
        out[(*n)++] = SOPP(0x00u, 1); // s_nop 1 (2-cycle GCN3 DPP VALU hazard guard)
        out[(*n)++] = VOP2(vop2_op, vreg, vreg, 0xfau);
        out[(*n)++] = (steps[i][1] << 24) | (steps[i][0] << 8) | vreg; // bound_ctrl:0
    }
}

// 1. Coalesced 16-lane/row FP32 GEMV (4 rows/wavefront, flat_load_dwordx4 + 4-step DPP)
//    USER_SGPR=8: s[0:1]=W, s[2:3]=x, s[4:5]=y, s6=rows, s7=cols, s8=tgid_x
//    VGPRs=20 (4), SGPRs=24 (2). Launch groups_x = (rows + 3) / 4.
static int build_gemv_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x1cu, 9, IMM(2), 8);              // s_lshl_b32 s9, s8, 2
    out[n++] = VOP2(0x10u, 1, 0, IMM(4));              // v_lshrrev_b32 v1, 4, v0
    out[n++] = VOP2(0x19u, 1, 1, 9);                   // v_add_u32 v1, vcc, s9, v1
    out[n++] = VOPC(0xdcu, 1, 6);                      // v_cmpx_gt_u32 vcc, s6, v1
    int br_done_idx = n++;
    out[n++] = SOP1(0x01u, 12, EXEC_LO);               // s_mov_b64 s[12:13], exec

    out[n++] = VOP2(0x13u, 2, 0, IMM(15));             // v_and_b32 v2, 15, v0
    out[n++] = VOP2(0x12u, 3, 2, IMM(2));              // v_lshlrev_b32 v3, 2, v2
    out[n++] = VOP2(0x12u, 4, 2, IMM(4));              // v_lshlrev_b32 v4, 4, v2

    out[n++] = VOP2(0x08u, 6, 1, 7);                   // v_mul_u32_u24 v6, s7, v1
    out[n++] = VOP2(0x12u, 6, 6, IMM(2));              // v_lshlrev_b32 v6, 2, v6
    out[n++] = VOP2(0x19u, 6, 6, VGPR(4));             // v_add_u32 v6, vcc, v4, v6
    out[n++] = VOP2(0x19u, 6, 6, 0);                   // v_add_u32 v6, vcc, s0, v6
    out[n++] = VOP1(0x01u, 7, 1);                      // v_mov_b32 v7, s1
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));              // v_addc_u32 v7, vcc, 0, v7, vcc

    out[n++] = VOP2(0x19u, 8, 4, 2);                   // v_add_u32 v8, vcc, s2, v4
    out[n++] = VOP1(0x01u, 9, 3);                      // v_mov_b32 v9, s3
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));              // v_addc_u32 v9, vcc, 0, v9, vcc

    out[n++] = VOP1(0x01u, 5, IMM(0));                 // v_mov_b32 v5, 0
    out[n++] = SOP1(0x00u, 10, IMM(0));                // s_mov_b32 s10, 0

    int loop_idx = n;
    out[n++] = VOPC(0xdcu, 3, 7);                      // v_cmpx_gt_u32 vcc, s7, v3
    out[n++] = 0xdc5c0000u; out[n++] = (10u << 24) | 6u; // flat_load_dwordx4 v[10:13], v[6:7]
    out[n++] = 0xdc5c0000u; out[n++] = (14u << 24) | 8u; // flat_load_dwordx4 v[14:17], v[8:9]
    out[n++] = SOPP(0x0cu, 0);                         // s_waitcnt 0
    out[n++] = VOP2(0x16u, 5, 14, VGPR(10));
    out[n++] = VOP2(0x16u, 5, 15, VGPR(11));
    out[n++] = VOP2(0x16u, 5, 16, VGPR(12));
    out[n++] = VOP2(0x16u, 5, 17, VGPR(13));
    out[n++] = VOP2(0x19u, 3, 3, IMM(64));
    out[n++] = VOP2(0x19u, 6, 6, LIT); out[n++] = 256u;
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 8, 8, LIT); out[n++] = 256u;
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = SOP2(0x00u, 10, IMM(64), 10);
    out[n++] = SOPC(0x0au, 7, 10);
    int br_loop_idx = n++;
    out[br_loop_idx] = SOPP(0x05u, loop_idx - (br_loop_idx + 1));

    out[n++] = SOP1(0x01u, EXEC_LO, 12);
    const uint32_t shifts[4] = { 8u, 4u, 2u, 1u };
    for (int s = 0; s < 4; s++) {
        out[n++] = SOPP(0x00u, 1);
        out[n++] = VOP2(0x01u, 5, 5, 0xfau);
        out[n++] = (0xffu << 24) | (1u << 19) | ((0x100u | shifts[s]) << 8) | 5u;
    }

    out[n++] = VOPC(0xdau, 2, IMM(0));
    out[n++] = VOP2(0x12u, 18, 1, IMM(2));
    out[n++] = VOP2(0x19u, 18, 18, 4);
    out[n++] = VOP1(0x01u, 19, 5);
    out[n++] = VOP2(0x1cu, 19, 19, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (5u << 8) | 18u; // flat_store_dword glc (keep hot in L2!)
    out[n++] = SOPP(0x0cu, 0);

    int done_idx = n;
    out[br_done_idx] = SOPP(0x08u, done_idx - (br_done_idx + 1));
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// 2. Copy (embedding lookup): dst[i] = src[i] for i < count
//    USER_SGPR=6: s[0:1]=src, s[2:3]=dst, s4=count, s5=0, s6=tgid_x
//    VGPRs=8 (1), SGPRs=16 (1). Launch groups_x = (count + 63) / 64.
static int build_copy_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x1cu, 7, IMM(6), 6);              // s7 = tgid_x << 6
    out[n++] = VOP2(0x19u, 1, 0, 7);                   // v1 = idx
    out[n++] = VOPC(0xdcu, 1, 4);                      // EXEC = (count > idx)
    int br_done = n++;
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));              // v2 = idx * 4
    out[n++] = VOP2(0x19u, 3, 2, 0);                   // v[3:4] = src + v2
    out[n++] = VOP1(0x01u, 4, 1);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (5u << 24) | 3u;// flat_load_dword v5, v[3:4]
    out[n++] = VOP2(0x19u, 6, 2, 2);                   // v[6:7] = dst + v2
    out[n++] = VOP1(0x01u, 7, 3);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = SOPP(0x0cu, 0);                         // s_waitcnt 0
    out[n++] = 0xdc710000u; out[n++] = (5u << 8) | 6u; // flat_store_dword v[6:7], v5 glc
    out[n++] = SOPP(0x0cu, 0);
    int done = n;
    out[br_done] = SOPP(0x08u, done - (br_done + 1));
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// 3. RMSNorm: o[i] = w[i] * x[i] / sqrt(mean(x^2) + 1e-5)
//    USER_SGPR=8: s[0:1]=x, s[2:3]=w, s[4:5]=o, s6=dim, s7=float_bits(1.0f/dim)
//    VGPRs=16 (3), SGPRs=24 (2). Launch groups_x = 1 (single 64-lane wave).
static int build_rmsnorm_shader(uint32_t *out) {
    int n = 0;
    // Phase 1: accumulate ss = sum(x[i]^2) in v5
    out[n++] = VOP1(0x01u, 5, IMM(0));                 // v5 = 0.0f
    out[n++] = VOP1(0x01u, 1, VGPR(0));                // v1 = i = tid
    out[n++] = SOP1(0x00u, 10, IMM(0));                // s10 = base = 0
    int l1 = n;
    out[n++] = SOP1(0x01u, 12, EXEC_LO);               // save EXEC
    out[n++] = VOPC(0xdcu, 1, 6);                      // EXEC = (dim > i)
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));              // v2 = i * 4
    out[n++] = VOP2(0x19u, 3, 2, 0);                   // v[3:4] = x + v2
    out[n++] = VOP1(0x01u, 4, 1);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (6u << 24) | 3u;// flat_load_dword v6, v[3:4]
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x16u, 5, 6, VGPR(6));             // v5 += v6 * v6
    out[n++] = SOP1(0x01u, EXEC_LO, 12);               // restore EXEC
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));             // i += 64
    out[n++] = SOP2(0x00u, 10, IMM(64), 10);           // base += 64
    out[n++] = SOPC(0x0au, 6, 10);                     // base < dim
    int br1 = n++;
    out[br1] = SOPP(0x05u, l1 - (br1 + 1));

    // Phase 2: 64-lane DPP sum -> lane 63 -> rsq -> broadcast to s11
    emit_dpp64_reduce(out, &n, 0x01u, 5);              // v_add_f32_dpp
    out[n++] = VOPC(0xdau, 0, IMM(63));                // EXEC = (tid == 63)
    out[n++] = VOP2(0x05u, 5, 5, 7);                   // v5 = (1/dim) * ss
    out[n++] = VOP2(0x01u, 5, 5, LIT); out[n++] = 0x3727c5acu; // v5 += 1e-5f
    out[n++] = VOP1(0x24u, 5, VGPR(5));                // v_rsq_f32 v5, v5
    out[n++] = VOP1(0x02u, 11, VGPR(5));               // v_readfirstlane_b32 s11, v5
    out[n++] = SOP1(0x01u, EXEC_LO, IMM_M1);           // exec = -1

    // Phase 3: normalize o[i] = w[i] * (s11 * x[i])
    out[n++] = VOP1(0x01u, 1, VGPR(0));                // v1 = tid
    out[n++] = SOP1(0x00u, 10, IMM(0));                // s10 = 0
    int l2 = n;
    out[n++] = VOPC(0xdcu, 1, 6);                      // EXEC = (dim > i)
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));              // v2 = i * 4
    out[n++] = VOP2(0x19u, 3, 2, 0);                   // v[3:4] = x + v2
    out[n++] = VOP1(0x01u, 4, 1);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = VOP2(0x19u, 8, 2, 2);                   // v[8:9] = w + v2
    out[n++] = VOP1(0x01u, 9, 3);
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (6u << 24) | 3u;// load x[i] -> v6
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 8u;// load w[i] -> v7
    out[n++] = VOP2(0x19u, 10, 2, 4);                  // v[10:11] = o + v2
    out[n++] = VOP1(0x01u, 11, 5);
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x05u, 6, 6, 11);                  // v6 = s11 * x[i]
    out[n++] = VOP2(0x05u, 6, 6, VGPR(7));             // v6 = w[i] * v6
    out[n++] = 0xdc710000u; out[n++] = (6u << 8) | 10u;// store o[i] glc
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 10, IMM(64), 10);
    out[n++] = SOPC(0x0au, 6, 10);
    int br2 = n++;
    out[br2] = SOPP(0x05u, l2 - (br2 + 1));

    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// 4. RoPE in-place on q[0..dim-1] and k[0..kv_dim-1] using precomputed [cos, sin] pairs at pos
//    USER_SGPR=8: s[0:1]=q, s[2:3]=k, s[4:5]=cs_pos, s6=dim/2, s7=kv_dim/2, s8=tgid_x
//    VGPRs=16 (3), SGPRs=16 (1). Launch groups_x = (dim/2 + 63) / 64.
static int build_rope_shader(uint32_t *out) {
    int n = 0;
    out[n++] = SOP2(0x1cu, 9, IMM(6), 8);              // s9 = tgid_x << 6
    out[n++] = VOP2(0x19u, 1, 0, 9);                   // v1 = pair_idx
    out[n++] = VOPC(0xdcu, 1, 6);                      // EXEC = (dim/2 > pair_idx)
    int br_done = n++;

    out[n++] = VOP2(0x12u, 2, 1, IMM(3));              // v2 = pair_idx * 8
    // Load cos (v6), sin (v7) from cs_pos + v2
    out[n++] = VOP2(0x19u, 3, 2, 4);
    out[n++] = VOP1(0x01u, 4, 5);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (6u << 24) | 3u;// cos -> v6
    out[n++] = VOP2(0x19u, 3, 3, IMM(4));
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 3u;// sin -> v7

    // Load q0 (v8), q1 (v9) from q + v2 (keep base in v[10:11])
    out[n++] = VOP2(0x19u, 10, 2, 0);
    out[n++] = VOP1(0x01u, 11, 1);
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (8u << 24) | 10u;
    out[n++] = VOP2(0x19u, 12, 10, IMM(4));
    out[n++] = VOP1(0x01u, 13, VGPR(11));
    out[n++] = VOP2(0x1cu, 13, 13, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (9u << 24) | 12u;
    out[n++] = SOPP(0x0cu, 0);

    // nq0 = q0*cos - q1*sin (v14); nq1 = q0*sin + q1*cos (v15)
    out[n++] = VOP2(0x05u, 14, 8, VGPR(6));            // q0 * cos
    out[n++] = VOP2(0x05u, 15, 9, VGPR(7));            // q1 * sin
    out[n++] = VOP2(0x02u, 14, 15, VGPR(14));          // v14 = q0*cos - q1*sin (v_sub_f32: src0 - vsrc1!)
    out[n++] = VOP2(0x05u, 15, 8, VGPR(7));            // q0 * sin
    out[n++] = VOP2(0x16u, 15, 9, VGPR(6));            // v15 += q1 * cos
    out[n++] = 0xdc710000u; out[n++] = (14u << 8) | 10u;
    out[n++] = 0xdc710000u; out[n++] = (15u << 8) | 12u;

    // Now rotate k if pair_idx < kv_dim/2
    out[n++] = VOPC(0xdcu, 1, 7);                      // EXEC &= (kv_dim/2 > pair_idx)
    out[n++] = VOP2(0x19u, 10, 2, 2);
    out[n++] = VOP1(0x01u, 11, 3);
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (8u << 24) | 10u;
    out[n++] = VOP2(0x19u, 12, 10, IMM(4));
    out[n++] = VOP1(0x01u, 13, VGPR(11));
    out[n++] = VOP2(0x1cu, 13, 13, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (9u << 24) | 12u;
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x05u, 14, 8, VGPR(6));
    out[n++] = VOP2(0x05u, 15, 9, VGPR(7));
    out[n++] = VOP2(0x02u, 14, 15, VGPR(14));
    out[n++] = VOP2(0x05u, 15, 8, VGPR(7));
    out[n++] = VOP2(0x16u, 15, 9, VGPR(6));
    out[n++] = 0xdc710000u; out[n++] = (14u << 8) | 10u;
    out[n++] = 0xdc710000u; out[n++] = (15u << 8) | 12u;
    out[n++] = SOPP(0x0cu, 0);

    int done = n;
    out[br_done] = SOPP(0x08u, done - (br_done + 1));
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// 5. Fused Residual Add + RMSNorm: x[i] += y[i]; o[i] = w[i] * x[i] / sqrt(mean(x^2) + 1e-5)
//    Safe when o aliases y (Phase 1 finishes reading y before Phase 3 writes o).
//    USER_SGPR=10: s[0:1]=x, s[2:3]=y, s[4:5]=w, s[6:7]=o, s8=dim, s9=float_bits(1/dim)
//    VGPRs=16 (3), SGPRs=24 (2). Launch groups_x = 1.
static int build_add_rmsnorm_shader(uint32_t *out) {
    int n = 0;
    // Phase 1: x[i] += y[i], store x[i] glc, accumulate ss = sum(x[i]^2) in v5
    out[n++] = VOP1(0x01u, 5, IMM(0));
    out[n++] = VOP1(0x01u, 1, VGPR(0));
    out[n++] = SOP1(0x00u, 12, IMM(0));
    int l1 = n;
    out[n++] = SOP1(0x01u, 14, EXEC_LO);
    out[n++] = VOPC(0xdcu, 1, 8);                       // EXEC = (dim > i)
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 2, 0);                    // v[3:4] = x + v2
    out[n++] = VOP1(0x01u, 4, 1);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = VOP2(0x19u, 8, 2, 2);                    // v[8:9] = y + v2
    out[n++] = VOP1(0x01u, 9, 3);
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (6u << 24) | 3u; // load x[i]
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 8u; // load y[i]
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x01u, 6, 6, VGPR(7));              // v6 = x[i] + y[i]
    out[n++] = 0xdc710000u; out[n++] = (6u << 8) | 3u;  // store updated x[i] glc
    out[n++] = VOP2(0x16u, 5, 6, VGPR(6));              // ss += v6 * v6
    out[n++] = SOP1(0x01u, EXEC_LO, 14);
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 12, IMM(64), 12);
    out[n++] = SOPC(0x0au, 8, 12);
    int br1 = n++;
    out[br1] = SOPP(0x05u, l1 - (br1 + 1));
    out[n++] = SOPP(0x0cu, 0);                          // ensure all x stores complete before Phase 3 reads!

    // Phase 2: 64-lane DPP sum -> lane 63 -> rsq -> s13
    emit_dpp64_reduce(out, &n, 0x01u, 5);
    out[n++] = VOPC(0xdau, 0, IMM(63));
    out[n++] = VOP2(0x05u, 5, 5, 9);
    out[n++] = VOP2(0x01u, 5, 5, LIT); out[n++] = 0x3727c5acu;
    out[n++] = VOP1(0x24u, 5, VGPR(5));
    out[n++] = VOP1(0x02u, 13, VGPR(5));
    out[n++] = SOP1(0x01u, EXEC_LO, IMM_M1);

    // Phase 3: o[i] = w[i] * (s13 * x[i]) (use glc load on x[i] so we read fresh L2!)
    out[n++] = VOP1(0x01u, 1, VGPR(0));
    out[n++] = SOP1(0x00u, 12, IMM(0));
    int l2 = n;
    out[n++] = VOPC(0xdcu, 1, 8);
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 2, 0);
    out[n++] = VOP1(0x01u, 4, 1);
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = VOP2(0x19u, 8, 2, 4);                    // v[8:9] = w + v2
    out[n++] = VOP1(0x01u, 9, 5);
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = 0xdc510000u; out[n++] = (6u << 24) | 3u; // load updated x[i] glc!
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 8u; // load w[i]
    out[n++] = VOP2(0x19u, 10, 2, 6);                   // v[10:11] = o + v2
    out[n++] = VOP1(0x01u, 11, 7);
    out[n++] = VOP2(0x1cu, 11, 11, IMM(0));
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x05u, 6, 6, 13);
    out[n++] = VOP2(0x05u, 6, 6, VGPR(7));
    out[n++] = 0xdc710000u; out[n++] = (6u << 8) | 10u; // store o[i] glc
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 12, IMM(64), 12);
    out[n++] = SOPC(0x0au, 8, 12);
    int br2 = n++;
    out[br2] = SOPP(0x05u, l2 - (br2 + 1));
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// 6. SwiGLU: hb[i] = (hb[i] / (1 + exp(-hb[i]))) * hb2[i]
//    USER_SGPR=6: s[0:1]=hb, s[2:3]=hb2, s4=count, s5=0, s6=tgid_x
//    VGPRs=12 (2), SGPRs=16 (1). Launch groups_x = (count + 63) / 64.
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
    out[n++] = 0xdc500000u; out[n++] = (7u << 24) | 3u; // a = hb[i]
    out[n++] = 0xdc500000u; out[n++] = (8u << 24) | 5u; // b = hb2[i]
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x05u, 9, 7, LIT); out[n++] = 0xbfb8aa3bu; // v9 = -log2(e) * a
    out[n++] = VOP1(0x20u, 9, VGPR(9));                 // v9 = exp(-a)
    out[n++] = VOP2(0x01u, 9, 9, LIT); out[n++] = 0x3f800000u; // v9 = 1.0f + exp(-a)
    out[n++] = VOP1(0x22u, 9, VGPR(9));                 // v9 = 1 / (1 + exp(-a))
    out[n++] = VOP2(0x05u, 7, 7, VGPR(9));              // a * sigmoid(a)
    out[n++] = VOP2(0x05u, 7, 7, VGPR(8));              // * hb2[i]
    out[n++] = 0xdc710000u; out[n++] = (7u << 8) | 3u;  // store hb[i] glc
    out[n++] = SOPP(0x0cu, 0);
    int done = n;
    out[br_done] = SOPP(0x08u, done - (br_done + 1));
    out[n++] = SOPP(0x01u, 0);
    return n;
}

// 7. Multi-Head / GQA Attention (1 wavefront = 64 lanes per head h = tgid_x)
//    USER_SGPR=14:
//      s[0:1] = q_base, s[2:3] = k_cache_layer, s[4:5] = v_cache_layer,
//      s[6:7] = xb_base, s[8:9] = att_base (stride 1024 B/head = 256 floats),
//      s10 = n_pos (pos + 1), s11 = head_size, s12 = kv_dim,
//      s13 = float_bits(1/sqrt(head_size))
//      s14 = tgid_x (= h; kv_h = h for MHA, easily shifted for GQA!)
//    VGPRs=24 (5), SGPRs=32 (3). Launch groups_x = n_heads.
static int build_attn_shader(uint32_t *out) {
    int n = 0;
    // Compute head byte offsets:
    //   s15 = h * head_size * 4
    //   s16 = h * 1024 (att_head byte offset)
    //   s17 = kv_dim * 4 (byte stride per token t in k/v cache)
    out[n++] = SOP2(0x24u, 15, 11, 14);                 // s15 = h * head_size
    out[n++] = SOP2(0x1cu, 15, IMM(2), 15);             // s15 = h * head_size * 4
    out[n++] = SOP2(0x1cu, 16, IMM(10), 14);            // s16 = h * 1024
    out[n++] = SOP2(0x1cu, 17, IMM(2), 12);             // s17 = kv_dim * 4

    // Precompute head base pointers in VGPR pairs:
    //   v[16:17] = q_head  = q_base + s15
    //   v[18:19] = att_head = att_base + s16
    //   v[20:21] = k_head0 = k_cache_layer + s15
    //   v[22:23] = v_head0 = v_cache_layer + s15
    out[n++] = VOP1(0x01u, 1, 15);                      // v1 = s15
    out[n++] = VOP2(0x19u, 16, 1, 0);
    out[n++] = VOP1(0x01u, 17, 1);
    out[n++] = VOP2(0x1cu, 17, 17, IMM(0));

    out[n++] = VOP1(0x01u, 2, 16);                      // v2 = s16
    out[n++] = VOP2(0x19u, 18, 2, 8);
    out[n++] = VOP1(0x01u, 19, 9);
    out[n++] = VOP2(0x1cu, 19, 19, IMM(0));

    out[n++] = VOP2(0x19u, 20, 1, 2);
    out[n++] = VOP1(0x01u, 21, 3);
    out[n++] = VOP2(0x1cu, 21, 21, IMM(0));

    out[n++] = VOP2(0x19u, 22, 1, 4);
    out[n++] = VOP1(0x01u, 23, 5);
    out[n++] = VOP2(0x1cu, 23, 23, IMM(0));

    // ── Phase A: compute scores[t] for t = 0..n_pos-1, track max in v5 ──
    out[n++] = VOP1(0x01u, 5, LIT); out[n++] = 0xff7fffffu; // v5 = -3.4e38f
    out[n++] = VOP1(0x01u, 1, VGPR(0));                 // v1 = t = tid
    out[n++] = SOP1(0x00u, 18, IMM(0));                 // s18 = t_base = 0
    int la_outer = n;
    out[n++] = SOP1(0x01u, 20, EXEC_LO);                // save EXEC in s[20:21]
    out[n++] = VOPC(0xdcu, 1, 10);                      // EXEC = (n_pos > t)
    // k_ptr in v[6:7] = k_head0 + t * kv_dim * 4
    out[n++] = VOP2(0x08u, 2, 1, 17);                   // v2 = t * (kv_dim * 4)
    out[n++] = VOP2(0x19u, 6, 20, VGPR(2));
    out[n++] = VOP1(0x01u, 7, VGPR(21));
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    // q_ptr in v[8:9] = q_head
    out[n++] = VOP1(0x01u, 8, VGPR(16));
    out[n++] = VOP1(0x01u, 9, VGPR(17));
    out[n++] = VOP1(0x01u, 10, IMM(0));                 // v10 = score = 0.0f
    out[n++] = SOP1(0x00u, 19, 11);                     // s19 = d_rem = head_size (multiple of 4)
    int la_inner = n;
    out[n++] = 0xdc5c0000u; out[n++] = (11u << 24) | 8u;// flat_load_dwordx4 q[d..d+3] -> v[11:14]
    out[n++] = 0xdc5c0000u; out[n++] = (24u << 24) | 6u;// flat_load_dwordx4 k[t,d..d+3] -> v[24:27]
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x16u, 10, 24, VGPR(11));
    out[n++] = VOP2(0x16u, 10, 25, VGPR(12));
    out[n++] = VOP2(0x16u, 10, 26, VGPR(13));
    out[n++] = VOP2(0x16u, 10, 27, VGPR(14));
    out[n++] = VOP2(0x19u, 8, 8, IMM(16));
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 6, 6, IMM(16));
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = SOP2(0x01u, 19, IMM(4), 19);             // d_rem -= 4
    out[n++] = SOPC(0x08u, IMM(0), 19);                 // d_rem > 0
    int br_ai = n++;
    out[br_ai] = SOPP(0x05u, la_inner - (br_ai + 1));

    out[n++] = VOP2(0x05u, 10, 10, 13);                 // score *= inv_sqrt_hs
    // Store att_head[t] = score
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));               // v2 = t * 4
    out[n++] = VOP2(0x19u, 3, 18, VGPR(2));
    out[n++] = VOP1(0x01u, 4, VGPR(19));
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (10u << 8) | 3u;
    out[n++] = VOP2(0x0bu, 5, 5, VGPR(10));             // v5 = max(v5, score)
    out[n++] = SOP1(0x01u, EXEC_LO, 20);                // restore EXEC
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));              // t += 64
    out[n++] = SOP2(0x00u, 18, IMM(64), 18);            // t_base += 64
    out[n++] = SOPC(0x0au, 10, 18);                     // t_base < n_pos
    int br_ao = n++;
    out[br_ao] = SOPP(0x05u, la_outer - (br_ao + 1));
    out[n++] = SOPP(0x0cu, 0);

    // ── Phase B: 64-lane DPP max reduction -> s22 = max_score ──
    emit_dpp64_reduce(out, &n, 0x0bu, 5);               // v_max_f32_dpp
    out[n++] = VOPC(0xdau, 0, IMM(63));
    out[n++] = VOP1(0x02u, 22, VGPR(5));                // s22 = max_score
    out[n++] = SOP1(0x01u, EXEC_LO, IMM_M1);

    // ── Phase C: exp((score - max) * log2(e)) + sum reduction -> s23 = inv_sum ──
    out[n++] = VOP1(0x01u, 5, IMM(0));                  // v5 = sum = 0.0f
    out[n++] = VOP1(0x01u, 1, VGPR(0));                 // v1 = t = tid
    out[n++] = SOP1(0x00u, 18, IMM(0));                 // s18 = t_base = 0
    int lc = n;
    out[n++] = SOP1(0x01u, 20, EXEC_LO);
    out[n++] = VOPC(0xdcu, 1, 10);                      // EXEC = (n_pos > t)
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));
    out[n++] = VOP2(0x19u, 3, 18, VGPR(2));
    out[n++] = VOP1(0x01u, 4, VGPR(19));
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc510000u; out[n++] = (10u << 24) | 3u;// load score -> v10 (glc: bypass L1, read fresh L2!)
    out[n++] = SOPP(0x0cu, 0);
    // v10 = score - max_score -> note v_sub_f32(vdst, vsrc1, src0) = src0 - vsrc1!
    // So use v_subrev_f32 (0x03) OR put max in v11: v_mov v11, s22; v_sub_f32 v10, v11, v10!
    out[n++] = VOP1(0x01u, 11, 22);                     // v11 = max_score
    out[n++] = VOP2(0x02u, 10, 11, VGPR(10));           // v10 = v10 - v11 = score - max
    out[n++] = VOP2(0x05u, 10, 10, LIT); out[n++] = 0x3fb8aa3bu; // * log2(e)
    out[n++] = VOP1(0x20u, 10, VGPR(10));               // v_exp_f32
    out[n++] = 0xdc710000u; out[n++] = (10u << 8) | 3u; // store exp back to att_head[t]
    out[n++] = VOP2(0x01u, 5, 5, VGPR(10));             // sum += exp
    out[n++] = SOP1(0x01u, EXEC_LO, 20);
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 18, IMM(64), 18);
    out[n++] = SOPC(0x0au, 10, 18);
    int br_c = n++;
    out[br_c] = SOPP(0x05u, lc - (br_c + 1));
    out[n++] = SOPP(0x0cu, 0);

    emit_dpp64_reduce(out, &n, 0x01u, 5);               // v_add_f32_dpp
    out[n++] = VOPC(0xdau, 0, IMM(63));
    out[n++] = VOP1(0x22u, 5, VGPR(5));                 // v_rcp_f32 (1/sum)
    out[n++] = VOP1(0x02u, 23, VGPR(5));                // s23 = inv_sum
    out[n++] = SOP1(0x01u, EXEC_LO, IMM_M1);

    // ── Phase D: xb_head[d] = inv_sum * sum_t(att_head[t] * v_cache[t, h, d]) ──
    // xb_head in v[14:15] = xb_base + s15
    out[n++] = VOP1(0x01u, 1, 15);
    out[n++] = VOP2(0x19u, 14, 1, 6);
    out[n++] = VOP1(0x01u, 15, 7);
    out[n++] = VOP2(0x1cu, 15, 15, IMM(0));

    out[n++] = VOP1(0x01u, 1, VGPR(0));                 // v1 = d = tid
    out[n++] = SOP1(0x00u, 18, IMM(0));                 // s18 = d_base = 0
    int ld_outer = n;
    out[n++] = SOP1(0x01u, 20, EXEC_LO);
    out[n++] = VOPC(0xdcu, 1, 11);                      // EXEC = (head_size > d)
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));               // v2 = d * 4
    // v_cur in v[6:7] = v_head0 + d * 4
    out[n++] = VOP2(0x19u, 6, 22, VGPR(2));
    out[n++] = VOP1(0x01u, 7, VGPR(23));
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    // att_cur in v[8:9] = att_head
    out[n++] = VOP1(0x01u, 8, VGPR(18));
    out[n++] = VOP1(0x01u, 9, VGPR(19));
    out[n++] = VOP1(0x01u, 5, IMM(0));                  // acc = 0.0f
    out[n++] = SOP1(0x00u, 19, 10);                     // s19 = t_rem = n_pos

    // 4x unrolled overlapped Phase D loop (4x fewer memory stalls!)
    out[n++] = SOPC(0x0au, IMM(4), 19);                 // if (t_rem < 4) skip to tail
    int br_skip4 = n++;
    int ld_unroll4 = n;
    out[n++] = 0xdc5d0000u; out[n++] = (24u << 24) | 8u;// flat_load_dwordx4 glc w[t..t+3] -> v[24:27]
    out[n++] = 0xdc500000u; out[n++] = (10u << 24) | 6u;// v[t+0, d] -> v10
    out[n++] = VOP2(0x19u, 6, 6, 17);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (11u << 24) | 6u;// v[t+1, d] -> v11
    out[n++] = VOP2(0x19u, 6, 6, 17);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (12u << 24) | 6u;// v[t+2, d] -> v12
    out[n++] = VOP2(0x19u, 6, 6, 17);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = 0xdc500000u; out[n++] = (13u << 24) | 6u;// v[t+3, d] -> v13
    out[n++] = VOP2(0x19u, 6, 6, 17);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = VOP2(0x19u, 8, 8, IMM(16));              // att_cur += 16
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = SOPP(0x0cu, 0);                          // ONE waitcnt for all 4 steps!
    out[n++] = VOP2(0x16u, 5, 10, VGPR(24));
    out[n++] = VOP2(0x16u, 5, 11, VGPR(25));
    out[n++] = VOP2(0x16u, 5, 12, VGPR(26));
    out[n++] = VOP2(0x16u, 5, 13, VGPR(27));
    out[n++] = SOP2(0x01u, 19, IMM(4), 19);             // t_rem -= 4
    out[n++] = SOPC(0x09u, IMM(4), 19);                 // s_cmp_ge_u32 s19, 4
    int br_u4 = n++;
    out[br_u4] = SOPP(0x05u, ld_unroll4 - (br_u4 + 1));

    int ld_tail_check = n;
    out[br_skip4] = SOPP(0x05u, ld_tail_check - (br_skip4 + 1));
    out[n++] = SOPC(0x06u, IMM(0), 19);                 // s_cmp_eq_u32 s19, 0
    int br_skip1 = n++;
    int ld_inner = n;
    out[n++] = 0xdc510000u; out[n++] = (11u << 24) | 8u;// w_t = att_head[t] (glc: read fresh exp from L2!)
    out[n++] = 0xdc500000u; out[n++] = (12u << 24) | 6u;// v_td = v_cache[t, h, d]
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = VOP2(0x16u, 5, 12, VGPR(11));            // acc += w_t * v_td
    out[n++] = VOP2(0x19u, 8, 8, IMM(4));               // att_cur += 4
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));
    out[n++] = VOP2(0x19u, 6, 6, 17);                   // v_cur += kv_dim * 4
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));
    out[n++] = SOP2(0x01u, 19, IMM(1), 19);             // t_rem -= 1
    out[n++] = SOPC(0x08u, IMM(0), 19);                 // t_rem > 0
    int br_di = n++;
    out[br_di] = SOPP(0x05u, ld_inner - (br_di + 1));
    int ld_after_tail = n;
    out[br_skip1] = SOPP(0x05u, ld_after_tail - (br_skip1 + 1));

    out[n++] = VOP2(0x05u, 5, 5, 23);                   // acc *= inv_sum
    out[n++] = VOP2(0x19u, 3, 14, VGPR(2));             // xb_head + d * 4
    out[n++] = VOP1(0x01u, 4, VGPR(15));
    out[n++] = VOP2(0x1cu, 4, 4, IMM(0));
    out[n++] = 0xdc710000u; out[n++] = (5u << 8) | 3u;  // store xb[h, d] glc
    out[n++] = SOP1(0x01u, EXEC_LO, 20);
    out[n++] = VOP2(0x19u, 1, 1, IMM(64));
    out[n++] = SOP2(0x00u, 18, IMM(64), 18);
    out[n++] = SOPC(0x0au, 11, 18);                     // d_base < head_size
    int br_do = n++;
    out[br_do] = SOPP(0x05u, ld_outer - (br_do + 1));

    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}
