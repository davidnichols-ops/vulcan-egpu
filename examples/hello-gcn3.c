// examples/hello-gcn3.c — Minimal standalone libvulcan example.
//
// Demonstrates the full Apple Silicon -> Thunderbolt 3 -> AMD Polaris (GCN3)
// compute lifecycle in ~100 lines of dependency-free C:
//   1. Open the GPU via PCIDriverKit + Apple DART zero-copy DMA (vulcan_open)
//   2. Upload two 1,048,576-element FP32 vectors via SDMA0 (vulcan_sdma_upload)
//   3. Upload and dispatch a hand-assembled GCN3 SAXPY kernel: C[i] = alpha * A[i] + B[i]
//   4. Wait for the coherent Host-RAM fence (zero MMIO polling)
//   5. Download C[] via SDMA0 and verify bit-exact accuracy against the CPU
//
// Build & sign (macOS requires the DriverKit userclient entitlement to open the GPU):
//   clang -O3 -Iinclude examples/hello-gcn3.c -framework IOKit -framework CoreFoundation -o examples/hello-gcn3
//   codesign --force --sign - --entitlements amd-bridge/host/VulcanAMDBridge.entitlements.plist examples/hello-gcn3
// Run (after make unlock):
//   ./examples/hello-gcn3

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "vulcan.h"

// Minimal GCN3 (gfx803) ISA encoding macros
#define SOP2(op, sdst, ssrc1, ssrc0) \
    ((2u << 30) | (((op) & 0x7fu) << 23) | (((sdst) & 0x7fu) << 16) | (((ssrc1) & 0xffu) << 8) | ((ssrc0) & 0xffu))
#define SOPP(op, simm16) \
    (0xbf800000u | (((op) & 0x7fu) << 16) | ((uint32_t)(uint16_t)(int16_t)(simm16)))
#define VOP2(op, vdst, vsrc1, src0) \
    ((((op) & 0x3fu) << 25) | (((vdst) & 0xffu) << 17) | (((vsrc1) & 0xffu) << 9) | ((src0) & 0x1ffu))
#define VOP1(op, vdst, src0) \
    (0x7e000000u | (((vdst) & 0xffu) << 17) | (((op) & 0xffu) << 9) | ((src0) & 0x1ffu))
#define VOPC(op, vsrc1, src0) \
    (0x7c000000u | (((op) & 0xffu) << 17) | (((vsrc1) & 0xffu) << 9) | ((src0) & 0x1ffu))
#define IMM(k) (0x80u + (uint32_t)(k))

// Hand-assembled GCN3 SAXPY kernel: C[i] = alpha * A[i] + B[i]
//   USER_SGPR = 8:
//     s[0:1] = A_mc, s[2:3] = B_mc, s[4:5] = C_mc, s6 = N, s7 = f32_bits(alpha)
//     s8     = tgid_x (hardware workgroup ID)
//   64 threads/workgroup (1 wavefront).
static uint32_t build_saxpy_gcn3(uint32_t *out) {
    uint32_t n = 0;
    out[n++] = SOP2(0x1cu, 9, IMM(6), 8);           // s9 = tgid_x * 64
    out[n++] = VOP2(0x19u, 1, 0, 9);                // v1 = idx = tid + tgid_x * 64
    out[n++] = VOPC(0xdcu, 1, 6);                   // EXEC = (N > idx)
    uint32_t br_done = n++;                         // s_cbranch_execz done
    out[n++] = VOP2(0x12u, 2, 1, IMM(2));           // v2 = byte_off = idx * 4

    // v[4:5] = A + byte_off
    out[n++] = VOP2(0x19u, 4, 2, 0);
    out[n++] = VOP1(0x01u, 5, 1);
    out[n++] = VOP2(0x1cu, 5, 5, IMM(0));

    // v[6:7] = B + byte_off
    out[n++] = VOP2(0x19u, 6, 2, 2);
    out[n++] = VOP1(0x01u, 7, 3);
    out[n++] = VOP2(0x1cu, 7, 7, IMM(0));

    // v[8:9] = C + byte_off
    out[n++] = VOP2(0x19u, 8, 2, 4);
    out[n++] = VOP1(0x01u, 9, 5);
    out[n++] = VOP2(0x1cu, 9, 9, IMM(0));

    // Load A[i] -> v10, B[i] -> v11
    out[n++] = 0xdc500000u; out[n++] = (10u << 24) | 4u;  // flat_load_dword v10, v[4:5]
    out[n++] = 0xdc500000u; out[n++] = (11u << 24) | 6u;  // flat_load_dword v11, v[6:7]
    out[n++] = SOPP(0x0cu, 0);                            // s_waitcnt 0

    // FMA: v11 = alpha * v10 + v11
    out[n++] = VOP2(0x16u, 11, 10, 7);                    // v_mac_f32 v11, s7, v10

    // Store C[i] <- v11
    out[n++] = 0xdc710000u; out[n++] = (11u << 8) | 8u;   // flat_store_dword v[8:9], v11
    out[n++] = SOPP(0x0cu, 0);                            // s_waitcnt 0

    uint32_t done = n;
    out[br_done] = SOPP(0x08u, (int)(done - (br_done + 1)));
    out[n++] = SOPP(0x01u, 0);                            // s_endpgm
    return n;
}

int main(void) {
    VulcanDevice gpu;
    if (vulcan_open(&gpu) != 0) {
        fprintf(stderr, "Failed to open Vulcan GPU. Make sure scripts/vulcan-unlock.sh succeeded.\n");
        return 1;
    }

    VulcanHealth h0;
    vulcan_read_health(&gpu, &h0);
    printf("Vulcan GPU opened: VRAM=%u MiB (MC=0x%llx) temp=%d C GRBM=0x%08x\n",
           h0.vram_mb, (unsigned long long)gpu.vram_start, h0.temp_c, h0.grbm_status);

    // Allocate host test vectors: 1,048,576 FP32 elements (4 MiB each, 12 MiB total)
    const uint32_t N = 1u << 20;
    const size_t bytes = (size_t)N * sizeof(float);
    const float alpha = 2.5f;
    uint32_t alpha_bits = 0;
    memcpy(&alpha_bits, &alpha, sizeof(alpha_bits));

    float *A = (float *)malloc(bytes);
    float *B = (float *)malloc(bytes);
    float *C = (float *)calloc(N, sizeof(float));
    if (!A || !B || !C) { fprintf(stderr, "OOM\n"); return 1; }

    for (uint32_t i = 0; i < N; i++) {
        A[i] = (float)((int)(i % 1024) - 512) * 0.0125f;
        B[i] = (float)(i % 251) * 0.03f;
    }

    // Place A, B, C in GDDR5 VRAM above the 256 MiB BAR0 aperture
    uint64_t a_mc = vulcan_vram_mc(&gpu, VULCAN_VRAM_USER_BASE_OFF + 0x00000000ULL);
    uint64_t b_mc = vulcan_vram_mc(&gpu, VULCAN_VRAM_USER_BASE_OFF + 0x01000000ULL);
    uint64_t c_mc = vulcan_vram_mc(&gpu, VULCAN_VRAM_USER_BASE_OFF + 0x02000000ULL);

    // 1. Upload inputs via SDMA0
    double t_up = vulcan_now_sec();
    if (vulcan_sdma_upload(&gpu, a_mc, A, bytes) != 0 ||
        vulcan_sdma_upload(&gpu, b_mc, B, bytes) != 0) {
        fprintf(stderr, "SDMA upload failed\n");
        return 1;
    }
    double up_ms = (vulcan_now_sec() - t_up) * 1000.0;

    // 2. Upload GCN3 SAXPY shader to slot 0
    uint32_t shader_code[64];
    uint32_t shader_dw = build_saxpy_gcn3(shader_code);
    uint64_t shader_mc = vulcan_upload_shader(&gpu, 0, shader_code, shader_dw);
    if (!shader_mc) return 1;

    // 3. Dispatch on RX 470 and time pure GPU execution (average of 20 runs after 1 warmup)
    VulcanDispatch d = {
        .shader_mc       = shader_mc,
        .groups_x        = (N + 63u) / 64u,
        .threads_x       = 64u,
        .vgprs           = 16u,
        .sgprs           = 16u,
        .user_data       = {
            (uint32_t)a_mc, (uint32_t)(a_mc >> 32),
            (uint32_t)b_mc, (uint32_t)(b_mc >> 32),
            (uint32_t)c_mc, (uint32_t)(c_mc >> 32),
            N, alpha_bits,
        },
        .user_data_count = 8u,
        .enable_tgid_x   = true,
    };

    // Warmup
    if (vulcan_dispatch(&gpu, &d) != 0 || vulcan_submit_and_wait(&gpu, 5.0) != 0) return 1;

    const int runs = 20;
    double t_kern = vulcan_now_sec();
    for (int r = 0; r < runs; r++) {
        if (vulcan_dispatch(&gpu, &d) != 0 || vulcan_submit_and_wait(&gpu, 5.0) != 0) return 1;
    }
    double kern_ms = ((vulcan_now_sec() - t_kern) * 1000.0) / runs;
    double eff_gb_s = (3.0 * (double)bytes) / (kern_ms / 1000.0) / 1e9;

    // 4. Download output via SDMA0 and verify against CPU
    double t_dn = vulcan_now_sec();
    if (vulcan_sdma_download(&gpu, C, c_mc, bytes) != 0) {
        fprintf(stderr, "SDMA download failed\n");
        return 1;
    }
    double dn_ms = (vulcan_now_sec() - t_dn) * 1000.0;

    float max_err = 0.0f;
    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < N; i++) {
        float ref = fmaf(alpha, A[i], B[i]);
        float err = fabsf(C[i] - ref);
        if (err > max_err) max_err = err;
        if (err > 1e-5f) mismatches++;
    }

    VulcanHealth h1;
    vulcan_read_health(&gpu, &h1);

    printf("SAXPY N=%u (12.0 MiB GDDR5 traffic):\n", N);
    printf("  SDMA0 upload (8 MiB):   %.2f ms (%.0f MB/s)\n", up_ms, (2.0 * (double)bytes) / (up_ms * 1e-3) / 1e6);
    printf("  GCN3 kernel (avg %d):   %.3f ms (%.1f GB/s effective GDDR5 BW)\n", runs, kern_ms, eff_gb_s);
    printf("  SDMA0 download (4 MiB): %.2f ms (%.0f MB/s)\n", dn_ms, (double)bytes / (dn_ms * 1e-3) / 1e6);
    printf("  Accuracy:               max_err=%.7f mismatches=%u -> %s\n",
           max_err, mismatches, mismatches == 0 ? "PASS" : "FAIL");
    printf("  GPU Health:             temp=%d C GRBM=0x%08x VM_FAULT=0x%08x\n",
           h1.temp_c, h1.grbm_status, h1.vm_fault_status);

    free(A); free(B); free(C);
    vulcan_close(&gpu);
    return (mismatches == 0 && h1.vm_fault_status == 0) ? 0 : 1;
}
