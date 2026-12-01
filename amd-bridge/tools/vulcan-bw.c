// vulcan-bw.c — Bare-metal GCN3 GDDR5 streaming bandwidth + Thunderbolt latency
// + SDMA0 DMA throughput microbenchmark for AMD Radeon RX 470 8GB on Apple Silicon.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <IOKit/IOKitLib.h>
#include <CoreFoundation/CoreFoundation.h>
#include "vulcan-qwen-kernels.h"
#include "vulcan-env.h"

enum { kReadRegister32 = 4, kWriteBAR0_32 = 11, kWriteRegister32Raw = 12, kDmaAlloc = 13 };
#define SRBM_GFX_CNTL         0x0e44u
#define MC_VM_FB_LOCATION     0x2024u
#define VM_INVALIDATE_REQUEST (0x051eu * 4u)
#define VM_CTX0_FAULT_STATUS  (0x0536u * 4u)
#define HDP_INVALIDATE        0x2f30u
#define HDP_FLUSH             0x5480u
#define GRBM_CNTL             0x8000u
#define GRBM_STATUS           0x8010u
#define CP_ME_CNTL            0x86d8u
#define CP_RB0_RPTR           0x8700u
#define CP_RB_WPTR_DELAY      0x8704u
#define SH_MEM_BASES          0x8c28u
#define SH_MEM_APE1_BASE      0x8c2cu
#define SH_MEM_APE1_LIMIT     0x8c30u
#define SH_MEM_CONFIG         0x8c34u
#define CP_RB0_BASE           0xc100u
#define CP_RB0_CNTL           0xc104u
#define CP_RB0_RPTR_ADDR      0xc10cu
#define CP_RB0_RPTR_ADDR_HI   0xc110u
#define CP_RB0_WPTR           0xc114u
#define CP_RB_WPTR_POLL_LO    0xc118u
#define CP_RB_WPTR_POLL_HI    0xc11cu
#define CP_DEVICE_ID          0xc12cu
#define CP_ENDIAN_SWAP        0xc140u
#define CP_RB_VMID            0xc144u
#define CP_RB_DOORBELL_CNTL   0xc164u
#define CP_MAX_CONTEXT        0xc2b8u
#define CP_RB0_BASE_HI        0xc2c4u

#define PACKET3(op, n)         ((3u << 30) | (((op) & 0xffu) << 8) | (((n) & 0x3fffu) << 16))
#define PACKET3_COMPUTE(op, n) (PACKET3((op), (n)) | (1u << 1))
#define PACKET3_NOP_1DW        0xffff1000u
#define HOST_DMA_SIZE          (4u * 1024u * 1024u)
#define HOST_GART_VA           0x00800000ULL
#define HOST_FENCE_OFF         0x050000u
#define HOST_CP_RING_OFF       0x080000u
#define HOST_CP_RING_DWORDS    16384u
#define SHADER_BAR0            0x02250000u

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

// Pure coalesced GDDR5 streaming bandwidth kernel:
// Each 64-lane wavefront reads 4 x flat_load_dwordx4 = 4 KiB per loop iter (64B/lane)!
// Launches groups_x wavefronts, each doing iters iterations over [base .. base + total_bytes)
// s[0:1]=base, s[2:3]=sink_va, s4=iters_per_wave, s5=stride_per_wave (bytes), s6=tgid_x
static int build_bw_shader(uint32_t *out) {
    int n = 0;
    // base_wave = base + tgid_x * stride_per_wave + tid * 16
    out[n++] = SOP2(0x24u, 7, 5, 6);                     // s7 = tgid_x * stride_per_wave (low 32)
    out[n++] = VOP2(0x12u, 1, 0, IMM(4));                // v1 = tid * 16 (0..1008)
    out[n++] = VOP2(0x19u, 2, 1, 7);                     // v2 = s7 + v1
    out[n++] = VOP2(0x19u, 2, 2, 0);                     // v[2:3] = base + v2
    out[n++] = VOP1(0x01u, 3, 1);
    out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = VOP1(0x01u, 4, IMM(0));                   // acc = 0
    out[n++] = SOP1(0x00u, 8, 4);                        // s8 = iters
    int lp = n;
    // Issue 4 independent 128-bit coalesced loads (64 lanes x 64B = 4096 bytes/iter!)
    out[n++] = 0xdc5c0000u; out[n++] = (8u  << 24) | 2u; // +0
    out[n++] = VOP2(0x19u, 2, 2, LIT); out[n++] = 1024u;
    out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (12u << 24) | 2u; // +1024
    out[n++] = VOP2(0x19u, 2, 2, LIT); out[n++] = 1024u;
    out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (16u << 24) | 2u; // +2048
    out[n++] = VOP2(0x19u, 2, 2, LIT); out[n++] = 1024u;
    out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = 0xdc5c0000u; out[n++] = (20u << 24) | 2u; // +3072
    out[n++] = VOP2(0x19u, 2, 2, LIT); out[n++] = 1024u;
    out[n++] = VOP2(0x1cu, 3, 3, IMM(0));
    out[n++] = SOPP(0x0cu, 0);                           // s_waitcnt 0
    out[n++] = VOP2(0x01u, 4, 4, VGPR(8));
    out[n++] = VOP2(0x01u, 4, 4, VGPR(12));
    out[n++] = VOP2(0x01u, 4, 4, VGPR(16));
    out[n++] = VOP2(0x01u, 4, 4, VGPR(20));
    out[n++] = SOP2(0x01u, 8, IMM(1), 8);
    out[n++] = SOPC(0x08u, IMM(0), 8);
    int br = n++;
    out[br] = SOPP(0x05u, lp - (br + 1));
    // Lane 0 stores sink so loads are never dead
    out[n++] = VOPC(0xdau, 0, IMM(0));
    out[n++] = VOP1(0x01u, 6, 2); out[n++] = VOP1(0x01u, 7, 3);
    out[n++] = 0xdc710000u; out[n++] = (4u << 8) | 6u;
    out[n++] = SOPP(0x0cu, 0);
    out[n++] = SOPP(0x01u, 0);
    return n;
}

static io_connect_t conn;
static uint32_t rr(uint32_t off) { uint64_t i=off,o=0; uint32_t c=1; IOConnectCallScalarMethod(conn,kReadRegister32,&i,1,&o,&c); return (uint32_t)o; }
static void wr(uint32_t off, uint32_t val) { uint64_t i[2]={off,val}; uint32_t c=0; IOConnectCallScalarMethod(conn,kWriteRegister32Raw,i,2,NULL,&c); }
static void wb0(uint32_t off, uint32_t val) { uint64_t i[2]={off,val},o[2]={0}; uint32_t c=2; IOConnectCallScalarMethod(conn,kWriteBAR0_32,i,2,o,&c); }

int main(void) {
    io_iterator_t iter;
    IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUserService"), &iter);
    io_service_t svc = 0, cand;
    while ((cand = IOIteratorNext(iter))) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(cand, CFSTR("CFBundleIdentifier"), kCFAllocatorDefault, 0);
        int ok = vulcan_env_match_dext(v);
        if (v) CFRelease(v);
        if (ok) { svc = cand; break; }
        IOObjectRelease(cand);
    }
    IOObjectRelease(iter);
    if (!svc || IOServiceOpen(svc, mach_task_self(), 0, &conn) != KERN_SUCCESS) { fprintf(stderr, "open fail\n"); return 1; }
    IOObjectRelease(svc);

    uint64_t vram_start = ((uint64_t)(rr(MC_VM_FB_LOCATION) & 0xffffu)) << 24;
    uint64_t ain = HOST_DMA_SIZE, aout[12] = {0}; uint32_t oc = 12;
    IOConnectCallScalarMethod(conn, kDmaAlloc, &ain, 1, aout, &oc);
    mach_vm_address_t addr = 0; mach_vm_size_t len = 0;
    IOConnectMapMemory64(conn, 0, mach_task_self(), &addr, &len, kIOMapAnywhere);
    uint8_t *host = (uint8_t *)(uintptr_t)addr;

    uint32_t mapped = 0;
    for (uint32_t s = 0; s < aout[3] && s < 4; s++) {
        for (uint64_t p = 0; p < aout[5+s*2] && mapped < HOST_DMA_SIZE/4096u; p += 4096u) {
            uint64_t pte = ((aout[4+s*2] + p) & 0x0000fffffffff000ULL) | 0x77ULL;
            uint32_t bo = 0x0f000000u + ((uint32_t)(HOST_GART_VA/4096ULL) + mapped) * 8u;
            wb0(bo, (uint32_t)pte); wb0(bo+4, (uint32_t)(pte>>32)); mapped++;
        }
    }
    wr(HDP_FLUSH, 1); (void)rr(HDP_FLUSH); wr(HDP_INVALIDATE, 1); (void)rr(HDP_INVALIDATE);
    wr(VM_INVALIDATE_REQUEST, 1); (void)rr(VM_INVALIDATE_REQUEST);

    uint32_t sh[128]; int sdw = build_bw_shader(sh);
    for (int i = 0; i < sdw; i++) wb0(SHADER_BAR0 + (uint32_t)i * 4u, sh[i]);
    wr(HDP_FLUSH, 1); (void)rr(HDP_FLUSH); wr(HDP_INVALIDATE, 1); (void)rr(HDP_INVALIDATE);

    wr(CP_ME_CNTL, rr(CP_ME_CNTL) | 0x15000000u); wr(GRBM_CNTL, 0xffu);
    uint32_t *ring = (uint32_t *)(host + HOST_CP_RING_OFF);
    for (uint32_t i = 0; i < HOST_CP_RING_DWORDS; i++) ring[i] = PACKET3_NOP_1DW;
    memset(host + HOST_FENCE_OFF, 0, 512); __sync_synchronize();
    uint64_t rva = HOST_GART_VA + HOST_CP_RING_OFF, rpva = HOST_GART_VA + HOST_FENCE_OFF + 0x100u, wpva = HOST_GART_VA + HOST_FENCE_OFF + 0x108u;
    uint32_t rbc = 13u | (11u << 8) | (3u << 15) | (1u << 22);
    wr(CP_RB_WPTR_DELAY, 0); wr(CP_RB_VMID, 0); wr(CP_RB0_CNTL, rbc); wr(CP_RB0_CNTL, rbc | 0x80000000u);
    wr(CP_RB0_WPTR, 0); wr(CP_RB0_RPTR_ADDR, (uint32_t)rpva); wr(CP_RB0_RPTR_ADDR_HI, 0);
    wr(CP_RB_WPTR_POLL_LO, (uint32_t)wpva); wr(CP_RB_WPTR_POLL_HI, 0); usleep(2000);
    wr(CP_RB0_CNTL, rbc); wr(CP_RB0_BASE, (uint32_t)(rva >> 8)); wr(CP_RB0_BASE_HI, 0);
    wr(CP_RB_DOORBELL_CNTL, 0); wr(CP_MAX_CONTEXT, 7); wr(CP_ENDIAN_SWAP, 0); wr(CP_DEVICE_ID, 1);
    wr(CP_ME_CNTL, rr(CP_ME_CNTL) & ~0x15000000u); usleep(2000);

    uint32_t wptr = 0, seq = 0x5000u;
    volatile uint32_t *fence = (volatile uint32_t *)(host + HOST_FENCE_OFF);
    uint64_t sh_mc = vram_start + SHADER_BAR0, buf_mc = vram_start + 0x40000000ULL;
    uint64_t sink_va = HOST_GART_VA + HOST_FENCE_OFF + 0x200u, fence_va = HOST_GART_VA + HOST_FENCE_OFF;
    uint32_t coher = (1u<<18)|(1u<<22)|(1u<<23)|(1u<<27)|(1u<<29);

    // Measure 256 MiB GDDR5 read: 1024 waves x 64 iters x 4 KiB = 256 MiB (average over 10 runs!)
    uint32_t waves = 1024, iters = 64, stride = iters * 4096u;
    double best_gb_s = 0.0, sum_ms = 0.0;
    int runs = 10;
    for (int r = 0; r < runs; r++) {
        uint32_t pkts[96]; int n = 0;
        pkts[n++] = PACKET3(0x28u, 1); pkts[n++] = 0x80000000u; pkts[n++] = 0x80000000u;
        pkts[n++] = PACKET3(0x58u, 5); pkts[n++] = coher; pkts[n++] = 0xffffffffu; pkts[n++] = 0xffu; pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0x0au;
        pkts[n++] = PACKET3_COMPUTE(0x76u, 8); pkts[n++] = 0x2e04u - 0x2c00u;
        pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 64; pkts[n++] = 1; pkts[n++] = 1; pkts[n++] = 0; pkts[n++] = 0;
        pkts[n++] = PACKET3_COMPUTE(0x76u, 10); pkts[n++] = 0x2e0cu - 0x2c00u;
        pkts[n++] = (uint32_t)(sh_mc >> 8); pkts[n++] = (uint32_t)(sh_mc >> 40);
        pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0;
        pkts[n++] = 5u | (1u << 6) | (0xc0u << 12) | (1u << 21); // 24 VGPR, 16 SGPR
        pkts[n++] = (6u << 1) | (1u << 7);
        pkts[n++] = 0; pkts[n++] = 0;
        pkts[n++] = PACKET3_COMPUTE(0x76u, 16); pkts[n++] = 0x2e16u - 0x2c00u;
        pkts[n++] = 0xffffffffu; pkts[n++] = 0xffffffffu; pkts[n++] = 0; pkts[n++] = 0xffffffffu; pkts[n++] = 0xffffffffu;
        for (int i = 0; i < 11; i++) pkts[n++] = 0;
        pkts[n++] = PACKET3_COMPUTE(0x76u, 6); pkts[n++] = 0x2e40u - 0x2c00u;
        pkts[n++] = (uint32_t)buf_mc; pkts[n++] = (uint32_t)(buf_mc >> 32);
        pkts[n++] = (uint32_t)sink_va; pkts[n++] = (uint32_t)(sink_va >> 32);
        pkts[n++] = iters; pkts[n++] = stride;
        pkts[n++] = PACKET3_COMPUTE(0x15u, 3); pkts[n++] = waves; pkts[n++] = 1; pkts[n++] = 1; pkts[n++] = 5u;
        pkts[n++] = PACKET3(0x46u, 0); pkts[n++] = 0x0407u;
        pkts[n++] = PACKET3(0x58u, 5); pkts[n++] = coher; pkts[n++] = 0xffffffffu; pkts[n++] = 0xffu; pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0x0au;
        pkts[n++] = PACKET3(0x37u, 3); pkts[n++] = (5u << 8) | (1u << 20);
        pkts[n++] = (uint32_t)fence_va; pkts[n++] = (uint32_t)(fence_va >> 32); pkts[n++] = ++seq;
        while (n % 8 != 0) pkts[n++] = PACKET3_NOP_1DW;
        *fence = 0;
        for (int i = 0; i < n; i++) ring[(wptr + (uint32_t)i) & (HOST_CP_RING_DWORDS - 1u)] = pkts[i];
        __sync_synchronize();
        double t0 = now_s();
        wptr = (wptr + (uint32_t)n) & (HOST_CP_RING_DWORDS - 1u);
        wr(CP_RB0_WPTR, wptr);
        while (*fence != seq) { if (now_s() - t0 > 5.0) { fprintf(stderr, "timeout\n"); return 2; } }
        double dt = now_s() - t0;
        double gb_s = (256.0 * 1024.0 * 1024.0) / dt / 1e9;
        if (gb_s > best_gb_s) best_gb_s = gb_s;
        sum_ms += dt * 1000.0;
    }
    printf("GDDR5_STREAM_256MiB: avg=%.3f ms (%.1f GB/s) peak=%.1f GB/s grbm=0x%08x fault=0x%08x\n",
           sum_ms / runs, (256.0 * 1024.0 * 1024.0) / ((sum_ms / runs) / 1000.0) / 1e9,
           best_gb_s, rr(GRBM_STATUS), rr(VM_CTX0_FAULT_STATUS));
    return 0;
}
