// vulcan-llama.c — Native C zero-copy Llama-2 (stories15M) inference runtime
// executing IEEE-754 FP32 matrix-vector multiplies (GEMV) on an AMD Radeon
// RX 470 8GB eGPU over Thunderbolt on Apple Silicon macOS.
//
// Architecture:
//   - Direct IOKit user-client connection to AMDRX580Driver (DEXT 1.0.11)
//   - 4 MiB persistent Apple DART/IOMMU coherent Mac RAM buffer mmap'd via
//     IOConnectMapMemory64 (zero-copy shared memory between Mac CPU & RX 470)
//   - Mapped into Polaris VMID0 GART (GPU VA 0x0080_0000, PTE_SYSTEM|SNOOPED)
//   - Bulk 4 MiB SDMA0 DMA upload of all 58 MiB stories15M weights into GDDR5 VRAM
//   - Hand-assembled GCN3 (gfx803) IEEE-754 FP32 v_mac_f32 GEMV compute shader
//     dispatched across all 32 CUs via CP RB0, reading weights from GDDR5 VRAM,
//     reading input vectors from Mac RAM, and writing outputs + completion fence
//     straight back into zero-copy Mac RAM over Thunderbolt!

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <poll.h>
#include <ctype.h>
#include <IOKit/IOKitLib.h>
#include <CoreFoundation/CoreFoundation.h>
#include "vulcan-env.h"

// ─── DEXT selectors ──────────────────────────────────────────────────────────
enum {
    kReadBAR0_32        = 1,
    kReadRegister32     = 4,
    kWriteBAR0_32       = 11,
    kWriteRegister32Raw = 12,
    kDmaAlloc           = 13,
    kDmaFree            = 17,
};

// ─── Polaris BAR5 byte offsets ───────────────────────────────────────────────
#define SRBM_GFX_CNTL         0x0e44u
#define MC_VM_FB_LOCATION     0x2024u
#define VM_INVALIDATE_REQUEST (0x051eu * 4u)
#define VM_CTX0_FAULT_STATUS  (0x0536u * 4u)
#define VM_CTX0_FAULT_ADDR    (0x053eu * 4u)
#define HDP_INVALIDATE        0x2f30u
#define HDP_FLUSH             0x5480u
#define GRBM_CNTL             0x8000u
#define GRBM_STATUS           0x8010u
#define GRBM_STATUS2          0x8008u
#define CP_ME_CNTL            0x86d8u
#define CP_RB0_RPTR           0x8700u
#define CP_RB_WPTR_DELAY      0x8704u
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
#define SH_MEM_BASES          0x8c28u
#define SH_MEM_APE1_BASE      0x8c2cu
#define SH_MEM_APE1_LIMIT     0x8c30u
#define SH_MEM_CONFIG         0x8c34u
#define SDMA0_GFX_RB_RPTR     0xd20cu
#define SDMA0_GFX_RB_WPTR     0xd210u

// ─── SDMA v3 opcodes ─────────────────────────────────────────────────────────
#define SDMA_OP_NOP             0u
#define SDMA_OP_COPY            1u
#define SDMA_SUBOP_COPY_LINEAR  0u
#define SDMA_OP_FENCE           5u

// ─── PM4 opcodes & compute SH registers ──────────────────────────────────────
#define PACKET3(op, n)          ((3u << 30) | (((op) & 0xffu) << 8) | (((n) & 0x3fffu) << 16))
#define PACKET3_COMPUTE(op, n)  (PACKET3((op), (n)) | (1u << 1))
#define PACKET3_NOP_1DW         0xffff1000u
#define PACKET3_DISPATCH_DIRECT 0x15u
#define PACKET3_CONTEXT_CONTROL 0x28u
#define PACKET3_WRITE_DATA      0x37u
#define PACKET3_EVENT_WRITE     0x46u
#define PACKET3_ACQUIRE_MEM     0x58u
#define PACKET3_SET_SH_REG      0x76u
#define SH_START                0x2c00u

#define mmCOMPUTE_START_X                0x2e04u
#define mmCOMPUTE_NUM_THREAD_X           0x2e07u
#define mmCOMPUTE_PGM_LO                 0x2e0cu
#define mmCOMPUTE_PGM_RSRC1              0x2e12u
#define mmCOMPUTE_STATIC_THREAD_MGMT_SE0 0x2e16u
#define mmCOMPUTE_STATIC_THREAD_MGMT_SE2 0x2e19u
#define mmCOMPUTE_USER_DATA_0            0x2e40u

// ─── VRAM & Host GART Memory Layout ──────────────────────────────────────────
#define HOST_DMA_SIZE         (4u * 1024u * 1024u)   // 4 MiB persistent DART buffer
#define HOST_GART_VA          0x00800000ULL          // GPU VA 8 MiB..12 MiB
#define GART_TABLE_BAR0       0x0f000000u            // VMID0 GART page table in BAR0
#define PTE_SYSTEM_RW_SNOOP   0x77ULL                // VALID|SYSTEM|SNOOPED|EXECUTABLE|R|W

#define HOST_X_OFF            0x000000u              // Input vector x (64 KiB)
#define HOST_Y_OFF            0x010000u              // Output vectors y0/y1/y2 (256 KiB total)
#define HOST_FENCE_OFF        0x050000u              // Fence dword (+0x00), RPTR WB (+0x100), WPOLL (+0x108)
#define HOST_CP_RING_OFF      0x080000u              // Zero-copy CP RB0 ring in Mac Host RAM (64 KiB = 16384 dw!)
#define HOST_CP_RING_DWORDS   16384u
#define HOST_CP_RING_BUFSZ    13u                    // log2(65536 / 8)
#define HOST_UPLOAD_OFF       0x100000u              // 2 MiB SDMA staging buffer (never overlaps CP ring!)
#define HOST_UPLOAD_FENCE_OFF 0x380000u              // SDMA upload fence dword

#define SDMA_RING_BAR0        0x02000000u
#define SDMA_RING_DWORDS      1024u
#define SHADER_BASE_BAR0      0x02240000u            // 7 x 2 KiB shader slots in VRAM
#define SHADER_SLOT_STRIDE    0x800u
#define WEIGHTS_VRAM_OFF      0x04000000ULL          // 64 MiB offset in 8 GiB VRAM
#define ROPE_VRAM_OFF         0x08000000ULL          // 128 MiB: precomputed RoPE [cos, sin] table
#define ACT_VRAM_OFF          0x08100000ULL          // 129 MiB: GPU-resident activations & KV cache

enum {
    SH_GEMV = 0, SH_COPY = 1, SH_RMSNORM = 2, SH_ROPE = 3,
    SH_ADD_RMSNORM = 4, SH_SWIGLU = 5, SH_ATTN = 6, SH_COUNT = 7
};

#include "vulcan-gcn3-kernels.h"

// ─── Direct IOKit RX 470 GPU Runtime ─────────────────────────────────────────
typedef struct {
    io_connect_t conn;
    uint64_t     vram_start;
    uint8_t     *host_ptr;      // zero-copy mmap'd Mac Host RAM (4 MiB)
    uint64_t     host_size;
    uint32_t     cp_wptr;
    uint32_t     sdma_wptr_dw;
    uint32_t     fence_seq;
    uint64_t     gemv_calls;
    uint64_t     gemv_flops;
    double       gemv_seconds;
    double       submit_seconds;
    double       wait_seconds;
    double       wcls_wait_seconds;
} GpuCtx;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t gpu_rr(GpuCtx *g, uint32_t off) {
    uint64_t in = off, out = 0; uint32_t oc = 1;
    kern_return_t kr = IOConnectCallScalarMethod(g->conn, kReadRegister32, &in, 1, &out, &oc);
    if (kr != KERN_SUCCESS) { fprintf(stderr, "rr(0x%x) failed 0x%x\n", off, kr); exit(2); }
    return (uint32_t)out;
}

static void gpu_wr(GpuCtx *g, uint32_t off, uint32_t val) {
    uint64_t in[2] = { off, val }; uint32_t oc = 0;
    kern_return_t kr = IOConnectCallScalarMethod(g->conn, kWriteRegister32Raw, in, 2, NULL, &oc);
    if (kr != KERN_SUCCESS) { fprintf(stderr, "wr(0x%x) failed 0x%x\n", off, kr); exit(2); }
}

static void gpu_wb0(GpuCtx *g, uint32_t off, uint32_t val) {
    uint64_t in[2] = { off, val }; uint64_t out[2] = {0}; uint32_t oc = 2;
    kern_return_t kr = IOConnectCallScalarMethod(g->conn, kWriteBAR0_32, in, 2, out, &oc);
    if (kr != KERN_SUCCESS) { fprintf(stderr, "wb0(0x%x) failed 0x%x\n", off, kr); exit(2); }
}

static void gpu_hdp_sync(GpuCtx *g) {
    gpu_wr(g, HDP_FLUSH, 1); (void)gpu_rr(g, HDP_FLUSH);
    gpu_wr(g, HDP_INVALIDATE, 1); (void)gpu_rr(g, HDP_INVALIDATE);
}

static int gpu_open(GpuCtx *g) {
    memset(g, 0, sizeof(*g));
    io_iterator_t iter;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUserService"), &iter) != KERN_SUCCESS)
        return -1;
    io_service_t svc = 0, cand;
    while ((cand = IOIteratorNext(iter))) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(cand, CFSTR("CFBundleIdentifier"), kCFAllocatorDefault, 0);
        int match = vulcan_env_match_dext(v);
        if (v) CFRelease(v);
        if (match) { svc = cand; break; }
        IOObjectRelease(cand);
    }
    IOObjectRelease(iter);
    if (!svc) return -1;
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &g->conn);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS) return -1;

    uint32_t fb_loc = gpu_rr(g, MC_VM_FB_LOCATION);
    g->vram_start = ((uint64_t)(fb_loc & 0xffffu)) << 24;
    if (!g->vram_start) { fprintf(stderr, "bad MC_VM_FB_LOCATION=0x%x\n", fb_loc); return -1; }

    // Allocate 4 MiB persistent DART-mapped Mac Host RAM buffer
    uint64_t alloc_in = HOST_DMA_SIZE;
    uint64_t alloc_out[12] = {0}; uint32_t oc = 12;
    kr = IOConnectCallScalarMethod(g->conn, kDmaAlloc, &alloc_in, 1, alloc_out, &oc);
    if (kr != KERN_SUCCESS || alloc_out[0] < HOST_DMA_SIZE || alloc_out[3] == 0) {
        fprintf(stderr, "kDmaAlloc failed kr=0x%x\n", kr);
        return -1;
    }

    // Zero-copy mmap the exact same Mac RAM pages into this process!
    mach_vm_address_t addr = 0; mach_vm_size_t len = 0;
    kr = IOConnectMapMemory64(g->conn, 0, mach_task_self(), &addr, &len, kIOMapAnywhere);
    if (kr != KERN_SUCCESS || !addr || len < HOST_DMA_SIZE) {
        fprintf(stderr, "IOConnectMapMemory64 failed kr=0x%x\n", kr);
        return -1;
    }
    g->host_ptr = (uint8_t *)(uintptr_t)addr;
    g->host_size = len;

    // Map all 1024 x 4 KiB pages of DART IOVA segments into Polaris VMID0 GART at HOST_GART_VA
    uint32_t seg_count = (uint32_t)alloc_out[3];
    uint32_t mapped = 0;
    for (uint32_t s = 0; s < seg_count && s < 4; s++) {
        uint64_t seg_iova = alloc_out[4 + s * 2];
        uint64_t seg_len  = alloc_out[5 + s * 2];
        for (uint64_t p = 0; p < seg_len && mapped < (HOST_DMA_SIZE / 4096u); p += 4096u) {
            uint64_t pte = ((seg_iova + p) & 0x0000fffffffff000ULL) | PTE_SYSTEM_RW_SNOOP;
            uint32_t pte_idx = (uint32_t)(HOST_GART_VA / 4096ULL) + mapped;
            uint32_t pte_bar0 = GART_TABLE_BAR0 + pte_idx * 8u;
            gpu_wb0(g, pte_bar0, (uint32_t)(pte & 0xffffffffu));
            gpu_wb0(g, pte_bar0 + 4u, (uint32_t)(pte >> 32));
            mapped++;
        }
    }
    gpu_hdp_sync(g);
    gpu_wr(g, VM_INVALIDATE_REQUEST, 1);
    (void)gpu_rr(g, VM_INVALIDATE_REQUEST);

    // Enable L1/L2 caching (MTYPE_NC=1) for SH_MEM so all 500 wavefronts share x[] in L2!
    // (ACQUIRE_MEM invalidates L1/L2 before every dispatch and flushes after every dispatch.)
    gpu_wr(g, SRBM_GFX_CNTL, 0);
    gpu_wr(g, SH_MEM_CONFIG, (3u << 3) | (1u << 5) | (3u << 8)); // UNALIGNED | DEFAULT_MTYPE=NC | APE1=UC
    gpu_wr(g, SH_MEM_BASES, 0x60006000u);
    gpu_wr(g, SH_MEM_APE1_BASE, 1);
    gpu_wr(g, SH_MEM_APE1_LIMIT, 0);

    // Upload all 7 hand-assembled GCN3 compute shaders to VRAM
    uint32_t shader[512];
    typedef int (*ShaderBuilder)(uint32_t *);
    ShaderBuilder builders[SH_COUNT] = {
        build_gemv_shader, build_copy_shader, build_rmsnorm_shader,
        build_rope_shader, build_add_rmsnorm_shader, build_swiglu_shader, build_attn_shader
    };
    int total_shader_dw = 0;
    for (int s = 0; s < SH_COUNT; s++) {
        int dw = builders[s](shader);
        if (dw * 4 > (int)SHADER_SLOT_STRIDE) { fprintf(stderr, "shader %d too big (%d dw)\n", s, dw); return -1; }
        uint32_t base = SHADER_BASE_BAR0 + (uint32_t)s * SHADER_SLOT_STRIDE;
        for (int i = 0; i < dw; i++) gpu_wb0(g, base + (uint32_t)i * 4u, shader[i]);
        total_shader_dw += dw;
    }
    gpu_hdp_sync(g);

    // Move CP RB0 ring directly into zero-copy Mac Host RAM (HOST_GART_VA + HOST_CP_RING_OFF)!
    // Eliminates ALL BAR0 writes + HDP flushes during inference -> 1 single MMIO doorbell per batch!
    gpu_wr(g, CP_ME_CNTL, gpu_rr(g, CP_ME_CNTL) | 0x15000000u);
    gpu_wr(g, GRBM_CNTL, 0xffu);
    uint32_t *ring = (uint32_t *)(g->host_ptr + HOST_CP_RING_OFF);
    for (uint32_t i = 0; i < HOST_CP_RING_DWORDS; i++) ring[i] = PACKET3_NOP_1DW;
    memset(g->host_ptr + HOST_FENCE_OFF, 0, 512);
    __sync_synchronize();

    uint64_t ring_va  = HOST_GART_VA + HOST_CP_RING_OFF;
    uint64_t rptr_va  = HOST_GART_VA + HOST_FENCE_OFF + 0x100u;
    uint64_t wpoll_va = HOST_GART_VA + HOST_FENCE_OFF + 0x108u;
    uint32_t rb_cntl  = (HOST_CP_RING_BUFSZ & 0x3fu) | ((HOST_CP_RING_BUFSZ - 2u) << 8) | (3u << 15) | (1u << 22);
    gpu_wr(g, CP_RB_WPTR_DELAY, 0);
    gpu_wr(g, CP_RB_VMID, 0);
    gpu_wr(g, CP_RB0_CNTL, rb_cntl);
    gpu_wr(g, CP_RB0_CNTL, rb_cntl | 0x80000000u);
    gpu_wr(g, CP_RB0_WPTR, 0);
    gpu_wr(g, CP_RB0_RPTR_ADDR, (uint32_t)(rptr_va & 0xfffffffcu));
    gpu_wr(g, CP_RB0_RPTR_ADDR_HI, (uint32_t)((rptr_va >> 32) & 0xffu));
    gpu_wr(g, CP_RB_WPTR_POLL_LO, (uint32_t)(wpoll_va & 0xffffffffu));
    gpu_wr(g, CP_RB_WPTR_POLL_HI, (uint32_t)(wpoll_va >> 32));
    usleep(2000);
    gpu_wr(g, CP_RB0_CNTL, rb_cntl);
    gpu_wr(g, CP_RB0_BASE, (uint32_t)((ring_va >> 8) & 0xffffffffu));
    gpu_wr(g, CP_RB0_BASE_HI, (uint32_t)(ring_va >> 40));
    gpu_wr(g, CP_RB_DOORBELL_CNTL, 0);
    gpu_wr(g, CP_MAX_CONTEXT, 7);
    gpu_wr(g, CP_ENDIAN_SWAP, 0);
    gpu_wr(g, CP_DEVICE_ID, 1);
    gpu_wr(g, CP_ME_CNTL, gpu_rr(g, CP_ME_CNTL) & ~0x15000000u);
    usleep(2000);

    g->cp_wptr = 0;
    g->sdma_wptr_dw = (gpu_rr(g, SDMA0_GFX_RB_WPTR) / 4u) % SDMA_RING_DWORDS;
    g->fence_seq = 0x1000u;

    fprintf(stderr, "VULCAN RX 470 ready: VRAM=0x%llx HostDMA=4MiB@IOVA=0x%llx->GART=0x%llx (%u pages) CP_RB0=HostRAM 7_GCN3_shaders=%d dw\n",
            (unsigned long long)g->vram_start, (unsigned long long)alloc_out[4],
            (unsigned long long)HOST_GART_VA, mapped, total_shader_dw);
    return 0;
}

// Fast SDMA0 bulk copy: Mac Host RAM (HOST_GART_VA + HOST_UPLOAD_OFF) -> RX 470 VRAM (vram_mc)
// SDMA3 COPY_LINEAR max byte_count per packet is 0x3fffe0 (~4 MiB - 32B); chunk at 2 MiB!
static int gpu_sdma_upload_to_vram(GpuCtx *g, uint64_t dst_vram_mc, const void *src, size_t bytes) {
    const uint8_t *p = (const uint8_t *)src;
    size_t remaining = bytes;
    uint64_t dst = dst_vram_mc;
    const size_t chunk_max = 2u * 1024u * 1024u; // 2 MiB per SDMA copy (< 0x3fffe0)

    while (remaining > 0) {
        size_t chunk = remaining > chunk_max ? chunk_max : remaining;
        memcpy(g->host_ptr + HOST_UPLOAD_OFF, p, chunk);
        __sync_synchronize();

        uint32_t seq = ++g->fence_seq;
        volatile uint32_t *fence_ptr = (volatile uint32_t *)(g->host_ptr + HOST_UPLOAD_FENCE_OFF);
        *fence_ptr = 0;
        __sync_synchronize();

        uint64_t src_va = HOST_GART_VA + HOST_UPLOAD_OFF;
        uint64_t fence_va = HOST_GART_VA + HOST_UPLOAD_FENCE_OFF;
        uint32_t pkts[12] = {
            SDMA_OP_COPY | (SDMA_SUBOP_COPY_LINEAR << 8),
            (uint32_t)chunk,
            0,
            (uint32_t)(src_va & 0xffffffffu),
            (uint32_t)(src_va >> 32),
            (uint32_t)(dst & 0xffffffffu),
            (uint32_t)(dst >> 32),
            SDMA_OP_NOP,
            SDMA_OP_FENCE,
            (uint32_t)(fence_va & 0xffffffffu),
            (uint32_t)(fence_va >> 32),
            seq,
        };
        for (int i = 0; i < 12; i++) {
            uint32_t idx = (g->sdma_wptr_dw + (uint32_t)i) % SDMA_RING_DWORDS;
            gpu_wb0(g, SDMA_RING_BAR0 + idx * 4u, pkts[i]);
        }
        gpu_hdp_sync(g);
        g->sdma_wptr_dw = (g->sdma_wptr_dw + 12u) % SDMA_RING_DWORDS;
        gpu_wr(g, SDMA0_GFX_RB_WPTR, g->sdma_wptr_dw * 4u);

        double t0 = now_sec();
        while (*fence_ptr != seq) {
            if (now_sec() - t0 > 5.0) {
                fprintf(stderr, "SDMA upload timeout dst=0x%llx rptr=%u wptr=%u\n",
                        (unsigned long long)dst, gpu_rr(g, SDMA0_GFX_RB_RPTR), g->sdma_wptr_dw * 4u);
                return -1;
            }
            usleep(50);
        }
        p += chunk;
        dst += chunk;
        remaining -= chunk;
    }
    return 0;
}

static void gpu_init_compute_state(GpuCtx *g) {
    uint64_t shader_mc = g->vram_start + SHADER_BASE_BAR0;
    uint32_t rsrc1 = 4u | (2u << 6) | (0xc0u << 12) | (1u << 21);
    uint32_t rsrc2 = (8u << 1) | (1u << 7);
    uint32_t coher_all = (1u << 18) | (1u << 22) | (1u << 23) | (1u << 27) | (1u << 29);
    uint64_t fence_va = HOST_GART_VA + HOST_FENCE_OFF;
    volatile uint32_t *fence_ptr = (volatile uint32_t *)(g->host_ptr + HOST_FENCE_OFF);
    uint32_t seq = ++g->fence_seq;
    *fence_ptr = 0;
    __sync_synchronize();

    uint32_t pkts[96];
    int n = 0;
    pkts[n++] = PACKET3(PACKET3_CONTEXT_CONTROL, 1);
    pkts[n++] = 0x80000000u; pkts[n++] = 0x80000000u;
    pkts[n++] = PACKET3(PACKET3_ACQUIRE_MEM, 5);
    pkts[n++] = coher_all; pkts[n++] = 0xffffffffu; pkts[n++] = 0xffu; pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0x0au;

    pkts[n++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 8);
    pkts[n++] = mmCOMPUTE_START_X - SH_START;
    pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0;
    pkts[n++] = 64; pkts[n++] = 1; pkts[n++] = 1;
    pkts[n++] = 0; pkts[n++] = 0;

    pkts[n++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 10);
    pkts[n++] = mmCOMPUTE_PGM_LO - SH_START;
    pkts[n++] = (uint32_t)((shader_mc >> 8) & 0xffffffffu);
    pkts[n++] = (uint32_t)(shader_mc >> 40);
    pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0;
    pkts[n++] = rsrc1; pkts[n++] = rsrc2; pkts[n++] = 0; pkts[n++] = 0;

    pkts[n++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 16);
    pkts[n++] = mmCOMPUTE_STATIC_THREAD_MGMT_SE0 - SH_START;
    pkts[n++] = 0xffffffffu; pkts[n++] = 0xffffffffu; pkts[n++] = 0;
    pkts[n++] = 0xffffffffu; pkts[n++] = 0xffffffffu;
    for (int i = 0; i < 11; i++) pkts[n++] = 0;

    pkts[n++] = PACKET3(PACKET3_WRITE_DATA, 3);
    pkts[n++] = (5u << 8) | (1u << 20);
    pkts[n++] = (uint32_t)(fence_va & 0xffffffffu);
    pkts[n++] = (uint32_t)(fence_va >> 32);
    pkts[n++] = seq;
    while (n % 8 != 0) pkts[n++] = PACKET3_NOP_1DW;

    uint32_t *ring = (uint32_t *)(g->host_ptr + HOST_CP_RING_OFF);
    for (int i = 0; i < n; i++)
        ring[(g->cp_wptr + (uint32_t)i) % HOST_CP_RING_DWORDS] = pkts[i];
    __sync_synchronize();
    g->cp_wptr = (g->cp_wptr + (uint32_t)n) % HOST_CP_RING_DWORDS;
    gpu_wr(g, CP_RB0_WPTR, g->cp_wptr);
    double t0 = now_sec();
    while (*fence_ptr != seq) {
        if (now_sec() - t0 > 5.0) { fprintf(stderr, "gpu_init_compute_state timeout\n"); exit(3); }
    }
}

// Ring-buffer PM4 command stream builder (writes directly to zero-copy Mac Host RAM!)
typedef struct {
    uint32_t *ring;
    uint32_t  wptr;
    uint64_t  vram_start;
    int       cur_shader;
} CmdBuf;

static inline void cb_emit(CmdBuf *cb, uint32_t dw) {
    cb->ring[cb->wptr & (HOST_CP_RING_DWORDS - 1u)] = dw;
    cb->wptr = (cb->wptr + 1u) & (HOST_CP_RING_DWORDS - 1u);
}

static void cb_bind_shader(CmdBuf *cb, int slot) {
    if (cb->cur_shader == slot) return;
    static const uint32_t rsrc1_tbl[SH_COUNT] = {
        4u | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_GEMV:        20 VGPR, 24 SGPR
        1u | (1u << 6) | (0xc0u << 12) | (1u << 21), // SH_COPY:         8 VGPR, 16 SGPR
        3u | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_RMSNORM:     16 VGPR, 24 SGPR
        3u | (1u << 6) | (0xc0u << 12) | (1u << 21), // SH_ROPE:        16 VGPR, 16 SGPR
        3u | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_ADD_RMSNORM: 16 VGPR, 24 SGPR
        2u | (1u << 6) | (0xc0u << 12) | (1u << 21), // SH_SWIGLU:      12 VGPR, 16 SGPR
        6u | (3u << 6) | (0xc0u << 12) | (1u << 21), // SH_ATTN:        28 VGPR, 32 SGPR
    };
    static const uint32_t rsrc2_tbl[SH_COUNT] = {
        (8u << 1) | (1u << 7),  // SH_GEMV
        (6u << 1) | (1u << 7),  // SH_COPY
        (8u << 1) | (1u << 7),  // SH_RMSNORM
        (8u << 1) | (1u << 7),  // SH_ROPE
        (10u << 1) | (1u << 7), // SH_ADD_RMSNORM
        (6u << 1) | (1u << 7),  // SH_SWIGLU
        (14u << 1) | (1u << 7), // SH_ATTN
    };
    uint64_t mc = cb->vram_start + SHADER_BASE_BAR0 + (uint64_t)slot * SHADER_SLOT_STRIDE;
    cb_emit(cb, PACKET3_COMPUTE(PACKET3_SET_SH_REG, 2));
    cb_emit(cb, mmCOMPUTE_PGM_LO - SH_START);
    cb_emit(cb, (uint32_t)((mc >> 8) & 0xffffffffu));
    cb_emit(cb, (uint32_t)(mc >> 40));
    cb_emit(cb, PACKET3_COMPUTE(PACKET3_SET_SH_REG, 2));
    cb_emit(cb, mmCOMPUTE_PGM_RSRC1 - SH_START);
    cb_emit(cb, rsrc1_tbl[slot]);
    cb_emit(cb, rsrc2_tbl[slot]);
    cb->cur_shader = slot;
}

static void cb_dispatch(CmdBuf *cb, int slot, uint32_t groups_x, const uint32_t *ud, int n_ud) {
    cb_bind_shader(cb, slot);
    cb_emit(cb, PACKET3_COMPUTE(PACKET3_SET_SH_REG, (uint32_t)n_ud));
    cb_emit(cb, mmCOMPUTE_USER_DATA_0 - SH_START);
    for (int i = 0; i < n_ud; i++) cb_emit(cb, ud[i]);
    cb_emit(cb, PACKET3_COMPUTE(PACKET3_DISPATCH_DIRECT, 3));
    cb_emit(cb, groups_x); cb_emit(cb, 1); cb_emit(cb, 1);
    cb_emit(cb, 0x5u);
}

// Fast intra-GPU barrier: wait for compute waves + invalidate L1 (keeps activations HOT in L2!)
static void cb_barrier_l1(CmdBuf *cb) {
    cb_emit(cb, PACKET3(PACKET3_EVENT_WRITE, 0));
    cb_emit(cb, 0x0407u); // CS_PARTIAL_FLUSH
    cb_emit(cb, PACKET3(PACKET3_ACQUIRE_MEM, 5));
    cb_emit(cb, (1u << 22)); // TCL1_ACTION_ENA only (L2 stays hot!)
    cb_emit(cb, 0xffffffffu); cb_emit(cb, 0xffu); cb_emit(cb, 0); cb_emit(cb, 0); cb_emit(cb, 0x0au);
}

static inline uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// ─── Minimal Llama-2 (llama2.c) Transformer Inference ────────────────────────
typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
} Config;

typedef struct {
    // CPU copy ONLY used in --verify reference comparison
    float *token_embedding_table;
    float *rms_att_weight;
    float *rms_ffn_weight;
    float *rms_final_weight;
    float *wq, *wk, *wv, *wo, *w1, *w2, *w3, *wcls;
    // RX 470 GDDR5 VRAM GPU addresses for ALL weights + precomputed RoPE table!
    uint64_t gpu_emb, gpu_rms_att, gpu_rms_ffn, gpu_rms_final;
    uint64_t gpu_wq, gpu_wk, gpu_wv, gpu_wo, gpu_w1, gpu_w2, gpu_w3, gpu_wcls;
    uint64_t gpu_rope_cs;
} TransformerWeights;

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
    float *key_cache, *value_cache;
} RunState;

static void rmsnorm(float *o, const float *x, const float *w, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) ss += x[j] * x[j];
    ss = 1.0f / sqrtf(ss / size + 1e-5f);
    for (int j = 0; j < size; j++) o[j] = w[j] * (ss * x[j]);
}

static void softmax(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < size; i++) { x[i] = expf(x[i] - max_val); sum += x[i]; }
    for (int i = 0; i < size; i++) x[i] /= sum;
}

static void cpu_matmul(float *y, const float *x, const float *w, int n, int d) {
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        const float *row = w + (size_t)i * (size_t)n;
        for (int j = 0; j < n; j++) val += row[j] * x[j];
        y[i] = val;
    }
}

// Full-GPU 1-doorbell transformer forward pass on the AMD Radeon RX 470 8GB!
// All 6 layers + RMSNorm + RoPE + KV-cache + Multi-Head Attention + SwiGLU +
// Residual Add + 32000x288 classifier execute autonomously in RX 470 GDDR5/L2
// from ONE single CP_RB0_WPTR doorbell and return logits straight to zero-copy Mac RAM!
static float *gpu_forward_full(Config *p, TransformerWeights *w, RunState *s, GpuCtx *g, int token, int pos) {
    int dim        = p->dim;
    int kv_dim     = (p->dim * p->n_kv_heads) / p->n_heads;
    int hidden_dim = p->hidden_dim;
    int head_size  = dim / p->n_heads;

    uint64_t act    = g->vram_start + ACT_VRAM_OFF;
    uint64_t v_x    = act + 0x000000ULL;
    uint64_t v_xb   = act + 0x010000ULL;
    uint64_t v_xb2  = act + 0x020000ULL;
    uint64_t v_hb   = act + 0x030000ULL;
    uint64_t v_hb2  = act + 0x040000ULL;
    uint64_t v_q    = act + 0x050000ULL;
    uint64_t v_att  = act + 0x060000ULL;
    uint64_t v_kc   = act + 0x100000ULL;
    uint64_t v_vc   = act + 0x400000ULL;

    uint64_t y_host_va = HOST_GART_VA + HOST_Y_OFF;
    uint64_t fence_va  = HOST_GART_VA + HOST_FENCE_OFF;
    volatile uint32_t *fence_ptr = (volatile uint32_t *)(g->host_ptr + HOST_FENCE_OFF);
    uint32_t seq = ++g->fence_seq;
    *fence_ptr = 0;
    __sync_synchronize();

    uint32_t inv_dim_bits = f32_bits(1.0f / (float)dim);
    uint32_t inv_sqrt_hs  = f32_bits(1.0f / sqrtf((float)head_size));
    uint64_t rope_pos_mc  = w->gpu_rope_cs + (uint64_t)pos * (uint64_t)(dim / 2) * 8ULL;

    double t_sub0 = now_sec();
    CmdBuf cb = {
        .ring = (uint32_t *)(g->host_ptr + HOST_CP_RING_OFF),
        .wptr = g->cp_wptr,
        .vram_start = g->vram_start,
        .cur_shader = -1,
    };

    // 0. Embedding copy + Layer 0 RMSNorm(xb, x, rms_att[0])
    uint64_t emb_src = w->gpu_emb + (uint64_t)token * (uint64_t)dim * 4ULL;
    uint32_t ud_copy[6] = { (uint32_t)emb_src, (uint32_t)(emb_src >> 32), (uint32_t)v_x, (uint32_t)(v_x >> 32), (uint32_t)dim, 0 };
    cb_dispatch(&cb, SH_COPY, (uint32_t)((dim + 63) / 64), ud_copy, 6);
    cb_barrier_l1(&cb);

    uint32_t ud_rn0[8] = {
        (uint32_t)v_x, (uint32_t)(v_x >> 32),
        (uint32_t)w->gpu_rms_att, (uint32_t)(w->gpu_rms_att >> 32),
        (uint32_t)v_xb, (uint32_t)(v_xb >> 32),
        (uint32_t)dim, inv_dim_bits
    };
    cb_dispatch(&cb, SH_RMSNORM, 1, ud_rn0, 8);
    cb_barrier_l1(&cb);

    uint64_t gemv_flops_tok = 0;
    uint64_t gemv_calls_tok = 0;

    for (int l = 0; l < p->n_layers; l++) {
        // 1. Concurrent Q, K, V GEMVs (v_xb already normalized! K & V write directly to KV cache)
        uint64_t loff_b = (uint64_t)l * (uint64_t)p->seq_len * (uint64_t)kv_dim * 4ULL;
        uint64_t k_cur  = v_kc + loff_b + (uint64_t)pos * (uint64_t)kv_dim * 4ULL;
        uint64_t v_cur  = v_vc + loff_b + (uint64_t)pos * (uint64_t)kv_dim * 4ULL;
        uint64_t wq_l   = w->gpu_wq + (uint64_t)l * (uint64_t)dim * (uint64_t)dim * 4ULL;
        uint64_t wk_l   = w->gpu_wk + (uint64_t)l * (uint64_t)dim * (uint64_t)kv_dim * 4ULL;
        uint64_t wv_l   = w->gpu_wv + (uint64_t)l * (uint64_t)dim * (uint64_t)kv_dim * 4ULL;

        uint32_t ud_q[8] = { (uint32_t)wq_l, (uint32_t)(wq_l >> 32), (uint32_t)v_xb, (uint32_t)(v_xb >> 32), (uint32_t)v_q,   (uint32_t)(v_q >> 32),   (uint32_t)dim,    (uint32_t)dim };
        uint32_t ud_k[8] = { (uint32_t)wk_l, (uint32_t)(wk_l >> 32), (uint32_t)v_xb, (uint32_t)(v_xb >> 32), (uint32_t)k_cur, (uint32_t)(k_cur >> 32), (uint32_t)kv_dim, (uint32_t)dim };
        uint32_t ud_v[8] = { (uint32_t)wv_l, (uint32_t)(wv_l >> 32), (uint32_t)v_xb, (uint32_t)(v_xb >> 32), (uint32_t)v_cur, (uint32_t)(v_cur >> 32), (uint32_t)kv_dim, (uint32_t)dim };
        cb_dispatch(&cb, SH_GEMV, (uint32_t)((dim + 3) / 4), ud_q, 8);
        cb_dispatch(&cb, SH_GEMV, (uint32_t)((kv_dim + 3) / 4), ud_k, 8);
        cb_dispatch(&cb, SH_GEMV, (uint32_t)((kv_dim + 3) / 4), ud_v, 8);
        cb_barrier_l1(&cb);

        // 2. RoPE in-place on Q and K_cur
        uint32_t ud_rope[8] = {
            (uint32_t)v_q, (uint32_t)(v_q >> 32),
            (uint32_t)k_cur, (uint32_t)(k_cur >> 32),
            (uint32_t)rope_pos_mc, (uint32_t)(rope_pos_mc >> 32),
            (uint32_t)(dim / 2), (uint32_t)(kv_dim / 2)
        };
        cb_dispatch(&cb, SH_ROPE, (uint32_t)((dim / 2 + 63) / 64), ud_rope, 8);
        cb_barrier_l1(&cb);

        // 3. Multi-Head Attention (4x vectorized Phase A + 4x unrolled Phase D!) -> writes v_xb
        uint64_t kc_l = v_kc + loff_b;
        uint64_t vc_l = v_vc + loff_b;
        uint32_t ud_attn[14] = {
            (uint32_t)v_q, (uint32_t)(v_q >> 32),
            (uint32_t)kc_l, (uint32_t)(kc_l >> 32),
            (uint32_t)vc_l, (uint32_t)(vc_l >> 32),
            (uint32_t)v_xb, (uint32_t)(v_xb >> 32),
            (uint32_t)v_att, (uint32_t)(v_att >> 32),
            (uint32_t)(pos + 1), (uint32_t)head_size, (uint32_t)kv_dim, inv_sqrt_hs
        };
        cb_dispatch(&cb, SH_ATTN, (uint32_t)p->n_heads, ud_attn, 14);
        cb_barrier_l1(&cb);

        // 4. Output projection Wo -> v_xb2, then FUSED ResAdd + FFN RMSNorm(x += xb2; xb = norm(x))!
        uint64_t wo_l = w->gpu_wo + (uint64_t)l * (uint64_t)dim * (uint64_t)dim * 4ULL;
        uint32_t ud_wo[8] = { (uint32_t)wo_l, (uint32_t)(wo_l >> 32), (uint32_t)v_xb, (uint32_t)(v_xb >> 32), (uint32_t)v_xb2, (uint32_t)(v_xb2 >> 32), (uint32_t)dim, (uint32_t)dim };
        cb_dispatch(&cb, SH_GEMV, (uint32_t)((dim + 3) / 4), ud_wo, 8);
        cb_barrier_l1(&cb);

        uint64_t rms_f = w->gpu_rms_ffn + (uint64_t)l * (uint64_t)dim * 4ULL;
        uint32_t ud_arn1[10] = {
            (uint32_t)v_x, (uint32_t)(v_x >> 32),
            (uint32_t)v_xb2, (uint32_t)(v_xb2 >> 32),
            (uint32_t)rms_f, (uint32_t)(rms_f >> 32),
            (uint32_t)v_xb, (uint32_t)(v_xb >> 32),
            (uint32_t)dim, inv_dim_bits
        };
        cb_dispatch(&cb, SH_ADD_RMSNORM, 1, ud_arn1, 10);
        cb_barrier_l1(&cb);

        // 5. Concurrent W1 & W3 GEMVs -> v_hb, v_hb2
        uint64_t w1_l = w->gpu_w1 + (uint64_t)l * (uint64_t)dim * (uint64_t)hidden_dim * 4ULL;
        uint64_t w3_l = w->gpu_w3 + (uint64_t)l * (uint64_t)dim * (uint64_t)hidden_dim * 4ULL;
        uint32_t ud_w1[8] = { (uint32_t)w1_l, (uint32_t)(w1_l >> 32), (uint32_t)v_xb, (uint32_t)(v_xb >> 32), (uint32_t)v_hb,  (uint32_t)(v_hb >> 32),  (uint32_t)hidden_dim, (uint32_t)dim };
        uint32_t ud_w3[8] = { (uint32_t)w3_l, (uint32_t)(w3_l >> 32), (uint32_t)v_xb, (uint32_t)(v_xb >> 32), (uint32_t)v_hb2, (uint32_t)(v_hb2 >> 32), (uint32_t)hidden_dim, (uint32_t)dim };
        cb_dispatch(&cb, SH_GEMV, (uint32_t)((hidden_dim + 3) / 4), ud_w1, 8);
        cb_dispatch(&cb, SH_GEMV, (uint32_t)((hidden_dim + 3) / 4), ud_w3, 8);
        cb_barrier_l1(&cb);

        // 6. SwiGLU: v_hb = silu(v_hb) * v_hb2
        uint32_t ud_swi[6] = { (uint32_t)v_hb, (uint32_t)(v_hb >> 32), (uint32_t)v_hb2, (uint32_t)(v_hb2 >> 32), (uint32_t)hidden_dim, 0 };
        cb_dispatch(&cb, SH_SWIGLU, (uint32_t)((hidden_dim + 63) / 64), ud_swi, 6);
        cb_barrier_l1(&cb);

        // 7. W2 GEMV -> v_xb2, then FUSED ResAdd + Next Layer (or Final!) RMSNorm -> v_xb!
        uint64_t w2_l = w->gpu_w2 + (uint64_t)l * (uint64_t)dim * (uint64_t)hidden_dim * 4ULL;
        uint32_t ud_w2[8] = { (uint32_t)w2_l, (uint32_t)(w2_l >> 32), (uint32_t)v_hb, (uint32_t)(v_hb >> 32), (uint32_t)v_xb2, (uint32_t)(v_xb2 >> 32), (uint32_t)dim, (uint32_t)hidden_dim };
        cb_dispatch(&cb, SH_GEMV, (uint32_t)((dim + 3) / 4), ud_w2, 8);
        cb_barrier_l1(&cb);

        uint64_t next_rms = (l + 1 < p->n_layers)
            ? (w->gpu_rms_att + (uint64_t)(l + 1) * (uint64_t)dim * 4ULL)
            : w->gpu_rms_final;
        uint32_t ud_arn2[10] = {
            (uint32_t)v_x, (uint32_t)(v_x >> 32),
            (uint32_t)v_xb2, (uint32_t)(v_xb2 >> 32),
            (uint32_t)next_rms, (uint32_t)(next_rms >> 32),
            (uint32_t)v_xb, (uint32_t)(v_xb >> 32),
            (uint32_t)dim, inv_dim_bits
        };
        cb_dispatch(&cb, SH_ADD_RMSNORM, 1, ud_arn2, 10);
        cb_barrier_l1(&cb);

        gemv_calls_tok += 7;
        gemv_flops_tok += 2ULL * ((uint64_t)dim * dim * 2ULL + (uint64_t)dim * kv_dim * 2ULL + (uint64_t)dim * hidden_dim * 3ULL);
    }

    // 8. Final 32,000 x 288 classifier (v_xb already normalized by final fused ADD_RMSNORM!)
    uint32_t ud_cls[8] = {
        (uint32_t)w->gpu_wcls, (uint32_t)(w->gpu_wcls >> 32),
        (uint32_t)v_xb, (uint32_t)(v_xb >> 32),
        (uint32_t)y_host_va, (uint32_t)(y_host_va >> 32),
        (uint32_t)p->vocab_size, (uint32_t)dim
    };
    cb_dispatch(&cb, SH_GEMV, (uint32_t)((p->vocab_size + 3) / 4), ud_cls, 8);
    gemv_calls_tok += 1;
    gemv_flops_tok += 2ULL * (uint64_t)p->vocab_size * (uint64_t)dim;

    // Final CS_PARTIAL_FLUSH + full L1/L2 flush to Mac Host RAM + ONE completion fence!
    uint32_t coher_all = (1u << 18) | (1u << 22) | (1u << 23) | (1u << 27) | (1u << 29);
    cb_emit(&cb, PACKET3(PACKET3_EVENT_WRITE, 0));
    cb_emit(&cb, 0x0407u);
    cb_emit(&cb, PACKET3(PACKET3_ACQUIRE_MEM, 5));
    cb_emit(&cb, coher_all); cb_emit(&cb, 0xffffffffu); cb_emit(&cb, 0xffu); cb_emit(&cb, 0); cb_emit(&cb, 0); cb_emit(&cb, 0x0au);
    cb_emit(&cb, PACKET3(PACKET3_WRITE_DATA, 3));
    cb_emit(&cb, (5u << 8) | (1u << 20));
    cb_emit(&cb, (uint32_t)(fence_va & 0xffffffffu));
    cb_emit(&cb, (uint32_t)(fence_va >> 32));
    cb_emit(&cb, seq);
    while (cb.wptr & 7u) cb_emit(&cb, PACKET3_NOP_1DW);

    // ONE SINGLE DOORBELL for the ENTIRE 6-layer transformer + classifier!!
    __sync_synchronize();
    g->cp_wptr = cb.wptr;
    gpu_wr(g, CP_RB0_WPTR, g->cp_wptr);

    double wait0 = now_sec();
    g->submit_seconds += (wait0 - t_sub0);
    while (*fence_ptr != seq) {
        if (now_sec() - wait0 > 5.0) {
            fprintf(stderr, "GPU full-forward timeout pos=%d rptr=%u wptr=%u grbm=0x%x fault=0x%x\n",
                    pos, gpu_rr(g, CP_RB0_RPTR), g->cp_wptr,
                    gpu_rr(g, GRBM_STATUS), gpu_rr(g, VM_CTX0_FAULT_STATUS));
            exit(3);
        }
    }
    double wait_dt = now_sec() - wait0;
    g->wait_seconds += wait_dt;
    __sync_synchronize();

    memcpy(s->logits, g->host_ptr + HOST_Y_OFF, (size_t)p->vocab_size * sizeof(float));
    g->gemv_calls += gemv_calls_tok;
    g->gemv_flops += gemv_flops_tok;
    g->gemv_seconds += (now_sec() - t_sub0);
    return s->logits;
}

static float *forward(Config *p, TransformerWeights *w, RunState *s, GpuCtx *gpu, int token, int pos, int use_gpu) {
    if (use_gpu) return gpu_forward_full(p, w, s, gpu, token, pos);

    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;

    memcpy(s->x, w->token_embedding_table + (size_t)token * dim, (size_t)dim * sizeof(float));

    for (int l = 0; l < p->n_layers; l++) {
        rmsnorm(s->xb, s->x, w->rms_att_weight + (size_t)l * dim, dim);

        size_t loff = (size_t)l * p->seq_len * kv_dim;
        s->k = s->key_cache + loff + (size_t)pos * kv_dim;
        s->v = s->value_cache + loff + (size_t)pos * kv_dim;

        cpu_matmul(s->q, s->xb, w->wq + (size_t)l * dim * dim, dim, dim);
        cpu_matmul(s->k, s->xb, w->wk + (size_t)l * dim * kv_dim, dim, kv_dim);
        cpu_matmul(s->v, s->xb, w->wv + (size_t)l * dim * kv_dim, dim, kv_dim);

        // RoPE
        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val), fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1;
            for (int v = 0; v < rotn; v++) {
                float *vec = v == 0 ? s->q : s->k;
                float v0 = vec[i], v1 = vec[i + 1];
                vec[i]     = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        // Multi-head attention
        for (int h = 0; h < p->n_heads; h++) {
            float *q = s->q + h * head_size;
            float *att = s->att + h * p->seq_len;
            for (int t = 0; t <= pos; t++) {
                float *k = s->key_cache + loff + (size_t)t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += q[i] * k[i];
                att[t] = score / sqrtf((float)head_size);
            }
            softmax(att, pos + 1);
            float *xb = s->xb + h * head_size;
            memset(xb, 0, (size_t)head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float *v = s->value_cache + loff + (size_t)t * kv_dim + (h / kv_mul) * head_size;
                float a = att[t];
                for (int i = 0; i < head_size; i++) xb[i] += a * v[i];
            }
        }

        cpu_matmul(s->xb2, s->xb, w->wo + (size_t)l * dim * dim, dim, dim);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];

        rmsnorm(s->xb, s->x, w->rms_ffn_weight + (size_t)l * dim, dim);

        cpu_matmul(s->hb,  s->xb, w->w1 + (size_t)l * dim * hidden_dim, dim, hidden_dim);
        cpu_matmul(s->hb2, s->xb, w->w3 + (size_t)l * dim * hidden_dim, dim, hidden_dim);

        // SwiGLU
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + expf(-val)));
            s->hb[i] = val * s->hb2[i];
        }

        cpu_matmul(s->xb, s->hb, w->w2 + (size_t)l * dim * hidden_dim, hidden_dim, dim);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb[i];
    }

    rmsnorm(s->x, s->x, w->rms_final_weight, dim);
    cpu_matmul(s->logits, s->x, w->wcls, dim, p->vocab_size);
    return s->logits;
}

// ─── Minimal BPE Tokenizer (llama2.c format) ─────────────────────────────────
typedef struct {
    char *str;
    int id;
} TokenIndex;

typedef struct {
    char **vocab;
    float *vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
} Tokenizer;

static int compare_tokens(const void *a, const void *b) {
    return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}

static int str_lookup(const char *str, TokenIndex *sorted_vocab, int vocab_size) {
    TokenIndex tok = { .str = (char *)str, .id = 0 };
    TokenIndex *res = bsearch(&tok, sorted_vocab, (size_t)vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

static int load_tokenizer(Tokenizer *t, const char *path, int vocab_size) {
    t->vocab_size = vocab_size;
    t->vocab = (char **)malloc((size_t)vocab_size * sizeof(char *));
    t->vocab_scores = (float *)malloc((size_t)vocab_size * sizeof(float));
    t->sorted_vocab = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    if (fread(&t->max_token_length, sizeof(int), 1, f) != 1) return -1;
    for (int i = 0; i < vocab_size; i++) {
        int len = 0;
        if (fread(&t->vocab_scores[i], sizeof(float), 1, f) != 1) return -1;
        if (fread(&len, sizeof(int), 1, f) != 1) return -1;
        t->vocab[i] = (char *)malloc((size_t)len + 1);
        if (fread(t->vocab[i], 1, (size_t)len, f) != (size_t)len) return -1;
        t->vocab[i][len] = '\0';
    }
    fclose(f);
    t->sorted_vocab = (TokenIndex *)malloc((size_t)vocab_size * sizeof(TokenIndex));
    for (int i = 0; i < vocab_size; i++) {
        t->sorted_vocab[i].str = t->vocab[i];
        t->sorted_vocab[i].id = i;
    }
    qsort(t->sorted_vocab, (size_t)vocab_size, sizeof(TokenIndex), compare_tokens);
    return 0;
}

static void encode_prompt(Tokenizer *t, const char *text, int bos, int *tokens, int *n_tokens, int max_out) {
    *n_tokens = 0;
    if (bos && *n_tokens < max_out) tokens[(*n_tokens)++] = 1;
    if (!text || text[0] == '\0') return;

    char *str_buf = (char *)malloc((size_t)t->max_token_length * 2 + 4);
    size_t str_len = 0;

    // SentencePiece dummy prefix space on non-empty prompts (matches llama2.c)
    int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
    if (dummy_prefix != -1 && *n_tokens < max_out) tokens[(*n_tokens)++] = dummy_prefix;

    for (const char *c = text; *c != '\0'; c++) {
        if (((unsigned char)(*c) & 0xC0) != 0x80) str_len = 0;
        str_buf[str_len++] = *c;
        str_buf[str_len] = '\0';
        if ((((unsigned char)(*(c + 1)) & 0xC0) == 0x80) && str_len < 4) continue;

        int id = str_lookup(str_buf, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            if (*n_tokens < max_out) tokens[(*n_tokens)++] = id;
        } else {
            for (size_t i = 0; i < str_len; i++) {
                if (*n_tokens < max_out) tokens[(*n_tokens)++] = (unsigned char)str_buf[i] + 3;
            }
        }
        str_len = 0;
    }

    // Merge best consecutive BPE pairs
    while (1) {
        float best_score = -1e10f;
        int best_id = -1;
        int best_idx = -1;
        for (int i = 0; i < (*n_tokens - 1); i++) {
            snprintf(str_buf, (size_t)t->max_token_length * 2 + 4, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(str_buf, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }
        if (best_idx == -1) break;
        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < (*n_tokens - 1); i++) tokens[i] = tokens[i + 1];
        (*n_tokens)--;
    }
    free(str_buf);
}

static const char *decode_tok(Tokenizer *t, int prev_token, int token) {
    const char *piece = t->vocab[token];
    if (prev_token == 1 && piece[0] == ' ') piece++;
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        static char byte_str[2];
        byte_str[0] = (char)byte_val;
        byte_str[1] = '\0';
        return byte_str;
    }
    return piece;
}

static int argmax(const float *v, int n) {
    int best = 0;
    float best_val = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > best_val) { best_val = v[i]; best = i; }
    }
    return best;
}

// ─── Temperature + Top-P Sampler ─────────────────────────────────────────────
typedef struct {
    float prob;
    int index;
} ProbIndex;

static uint32_t rng_u32(uint64_t *state) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (uint32_t)((*state * 0x2545F4914F6CDD1DULL) >> 32);
}

static float rng_f32(uint64_t *state) {
    return (rng_u32(state) >> 8) / 16777216.0f;
}

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const ProbIndex *)a)->prob;
    float pb = ((const ProbIndex *)b)->prob;
    if (pa > pb) return -1;
    if (pa < pb) return 1;
    return 0;
}

static int sample_logits(float *logits, int vocab_size, float temperature, float topp, uint64_t *rng_state, ProbIndex *probindex) {
    if (temperature <= 0.0f) return argmax(logits, vocab_size);
    for (int i = 0; i < vocab_size; i++) logits[i] /= temperature;
    softmax(logits, vocab_size);
    float coin = rng_f32(rng_state);
    if (topp <= 0.0f || topp >= 1.0f) {
        float cdf = 0.0f;
        for (int i = 0; i < vocab_size; i++) {
            cdf += logits[i];
            if (coin < cdf) return i;
        }
        return vocab_size - 1;
    }
    int n0 = 0;
    float cutoff = (1.0f - topp) / (float)(vocab_size - 1);
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = logits[i];
            n0++;
        }
    }
    qsort(probindex, (size_t)n0, sizeof(ProbIndex), cmp_prob_desc);
    float cum = 0.0f;
    int last_idx = n0 - 1;
    for (int i = 0; i < n0; i++) {
        cum += probindex[i].prob;
        if (cum > topp) { last_idx = i; break; }
    }
    float r = coin * cum;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) return probindex[i].index;
    }
    return probindex[last_idx].index;
}

static void print_json_str(FILE *out, const char *s) {
    fputc('"', out);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"') fputs("\\\"", out);
        else if (*p == '\\') fputs("\\\\", out);
        else if (*p == '\n') fputs("\\n", out);
        else if (*p == '\r') fputs("\\r", out);
        else if (*p == '\t') fputs("\\t", out);
        else if (*p < 0x20) fprintf(out, "\\u%04x", *p);
        else fputc(*p, out);
    }
    fputc('"', out);
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void decode_hex(const char *hex, char *out, size_t max_out) {
    size_t j = 0;
    for (size_t i = 0; hex[i] && hex[i + 1] && j + 1 < max_out; i += 2) {
        int hi = hex_val(hex[i]), lo = hex_val(hex[i + 1]);
        if (hi < 0 || lo < 0) break;
        out[j++] = (char)((hi << 4) | lo);
    }
    out[j] = '\0';
}

static int check_stop_stdin(void) {
    struct pollfd pfd = { .fd = STDIN_FILENO, .events = POLLIN, .revents = 0 };
    if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
        char buf[64];
        if (fgets(buf, sizeof(buf), stdin)) {
            if (strncmp(buf, "STOP", 4) == 0) return 1;
        }
    }
    return 0;
}

static void alloc_state(RunState *s, Config *p) {
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    s->x = calloc((size_t)p->dim, sizeof(float));
    s->xb = calloc((size_t)p->dim, sizeof(float));
    s->xb2 = calloc((size_t)p->dim, sizeof(float));
    s->hb = calloc((size_t)p->hidden_dim, sizeof(float));
    s->hb2 = calloc((size_t)p->hidden_dim, sizeof(float));
    s->q = calloc((size_t)p->dim, sizeof(float));
    s->att = calloc((size_t)p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc((size_t)p->vocab_size, sizeof(float));
    s->key_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
}

static void reset_state(RunState *s, Config *p) {
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    memset(s->x, 0, (size_t)p->dim * sizeof(float));
    memset(s->key_cache, 0, (size_t)p->n_layers * p->seq_len * kv_dim * sizeof(float));
    memset(s->value_cache, 0, (size_t)p->n_layers * p->seq_len * kv_dim * sizeof(float));
}

static void run_serve_loop(Config *cfg, TransformerWeights *w, Tokenizer *tok, GpuCtx *gpu,
                           uint64_t vram_base, double vram_mb, double upload_mbs, float verify_diff) {
    RunState state;
    alloc_state(&state, cfg);
    ProbIndex *probindex = (ProbIndex *)malloc((size_t)cfg->vocab_size * sizeof(ProbIndex));
    int *prompt_tokens = (int *)malloc((size_t)(cfg->seq_len + 8) * sizeof(int));

    printf("{\"type\":\"ready\",\"model\":\"stories15M.bin\",\"dim\":%d,\"layers\":%d,\"vocab\":%d,\"seq_len\":%d,"
           "\"vram_mb\":%.2f,\"upload_mb_s\":%.1f,\"verify_max_diff\":%.6g,"
           "\"vram_base\":\"0x%llx\",\"grbm\":\"0x%08x\",\"grbm2\":\"0x%08x\",\"vm_fault\":\"0x%08x\"}\n",
           cfg->dim, cfg->n_layers, cfg->vocab_size, cfg->seq_len,
           vram_mb, upload_mbs, verify_diff, (unsigned long long)vram_base,
           gpu_rr(gpu, GRBM_STATUS), gpu_rr(gpu, GRBM_STATUS2), gpu_rr(gpu, VM_CTX0_FAULT_STATUS));
    fflush(stdout);

    uint64_t total_gemvs = 0;
    uint64_t total_flops = 0;
    char line[16384];
    char prompt_buf[8192];

    while (fgets(line, sizeof(line), stdin)) {
        if (strncmp(line, "QUIT", 4) == 0) break;
        if (strncmp(line, "PING", 4) == 0) {
            printf("{\"type\":\"status\",\"grbm\":\"0x%08x\",\"grbm2\":\"0x%08x\",\"vm_fault\":\"0x%08x\","
                   "\"total_gemvs\":%llu,\"total_gflops\":%.3f}\n",
                   gpu_rr(gpu, GRBM_STATUS), gpu_rr(gpu, GRBM_STATUS2), gpu_rr(gpu, VM_CTX0_FAULT_STATUS),
                   (unsigned long long)total_gemvs, (double)total_flops / 1e9);
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "STOP", 4) == 0) continue;
        if (strncmp(line, "GEN ", 4) != 0) continue;

        int max_tokens = 128;
        float temp = 0.7f, topp = 0.9f;
        unsigned long long seed_in = 0;
        char hex_prompt[12288] = {0};
        int parsed = sscanf(line + 4, "%d %f %f %llu %12287s", &max_tokens, &temp, &topp, &seed_in, hex_prompt);
        if (parsed < 4) continue;
        if (parsed == 5 && strcmp(hex_prompt, "-") != 0)
            decode_hex(hex_prompt, prompt_buf, sizeof(prompt_buf));
        else
            prompt_buf[0] = '\0';

        if (max_tokens < 1) max_tokens = 1;
        if (max_tokens > cfg->seq_len - 1) max_tokens = cfg->seq_len - 1;
        uint64_t rng = seed_in ? (uint64_t)seed_in : (uint64_t)time(NULL) ^ 0x9e3779b97f4a7c15ULL;

        int n_prompt = 0;
        encode_prompt(tok, prompt_buf, 1, prompt_tokens, &n_prompt, cfg->seq_len - 2);
        if (n_prompt < 1) { prompt_tokens[0] = 1; n_prompt = 1; }

        reset_state(&state, cfg);
        gpu->gemv_calls = 0;
        gpu->gemv_flops = 0;
        gpu->gemv_seconds = 0;

        int token = prompt_tokens[0];
        int pos = 0;
        int generated = 0;
        int stopped = 0;
        double t_start = now_sec();
        double t_gen_start = t_start;
        int end_pos = n_prompt + max_tokens;
        if (end_pos > cfg->seq_len) end_pos = cfg->seq_len;

        while (pos < end_pos) {
            if (check_stop_stdin()) { stopped = 1; break; }
            float *logits = forward(cfg, w, &state, gpu, token, pos, 1);

            int next;
            if (pos < n_prompt - 1) {
                next = prompt_tokens[pos + 1];
            } else {
                if (pos == n_prompt - 1) {
                    t_gen_start = now_sec();
                    printf("{\"type\":\"prompt_done\",\"prompt_tokens\":%d,\"prefill_ms\":%.1f}\n",
                           n_prompt, (t_gen_start - t_start) * 1000.0);
                    fflush(stdout);
                }
                next = sample_logits(logits, cfg->vocab_size, temp, topp, &rng, probindex);
                if (next == 1) break; // EOS/BOS
                generated++;
                const char *piece = decode_tok(tok, token, next);
                double dt = now_sec() - t_gen_start;
                if (dt < 1e-4) dt = 1e-4;
                printf("{\"type\":\"token\",\"id\":%d,\"text\":", next);
                print_json_str(stdout, piece);
                printf(",\"pos\":%d,\"tok_s\":%.2f,\"gemvs\":%llu,\"gflops\":%.3f}\n",
                       pos, generated / dt, (unsigned long long)gpu->gemv_calls, (double)gpu->gemv_flops / 1e9);
                fflush(stdout);
            }
            token = next;
            pos++;
        }

        double total_s = now_sec() - t_start;
        double gen_s = now_sec() - t_gen_start;
        if (gen_s < 1e-4) gen_s = 1e-4;
        total_gemvs += gpu->gemv_calls;
        total_flops += gpu->gemv_flops;

        printf("{\"type\":\"done\",\"tokens\":%d,\"prompt_tokens\":%d,\"stopped\":%s,"
               "\"elapsed_s\":%.2f,\"gen_s\":%.2f,\"tok_s\":%.2f,"
               "\"gemvs\":%llu,\"gflops\":%.3f,\"total_gemvs\":%llu,\"total_gflops\":%.3f,"
               "\"grbm\":\"0x%08x\",\"grbm2\":\"0x%08x\",\"vm_fault\":\"0x%08x\"}\n",
               generated, n_prompt, stopped ? "true" : "false",
               total_s, gen_s, generated / gen_s,
               (unsigned long long)gpu->gemv_calls, (double)gpu->gemv_flops / 1e9,
               (unsigned long long)total_gemvs, (double)total_flops / 1e9,
               gpu_rr(gpu, GRBM_STATUS), gpu_rr(gpu, GRBM_STATUS2), gpu_rr(gpu, VM_CTX0_FAULT_STATUS));
        fflush(stdout);
    }

    free(probindex);
    free(prompt_tokens);
}

int main(int argc, char **argv) {
    int serve_mode = 0;
    int arg_idx = 1;
    if (argc > 1 && strcmp(argv[1], "--serve") == 0) {
        serve_mode = 1;
        arg_idx = 2;
    }
    char def_ckpt[PATH_MAX], def_tok[PATH_MAX];
    const char *ckpt_path = argc > arg_idx     ? argv[arg_idx]     : vulcan_env_path(def_ckpt, sizeof(def_ckpt), "amd-bridge/models/stories15M.bin");
    const char *tok_path  = argc > arg_idx + 1 ? argv[arg_idx + 1] : vulcan_env_path(def_tok,  sizeof(def_tok),  "amd-bridge/models/tokenizer.bin");
    int steps     = argc > arg_idx + 2 ? atoi(argv[arg_idx + 2]) : 96;
    int do_verify = argc > arg_idx + 3 ? atoi(argv[arg_idx + 3]) : 1;

    FILE *f = fopen(ckpt_path, "rb");
    if (!f) { perror(ckpt_path); return 1; }
    Config cfg;
    if (fread(&cfg, sizeof(Config), 1, f) != 1) return 1;
    int shared_weights = cfg.vocab_size > 0 ? 1 : 0;
    cfg.vocab_size = abs(cfg.vocab_size);

    fseek(f, 0, SEEK_END);
    long file_sz = ftell(f);
    size_t weight_bytes = (size_t)(file_sz - (long)sizeof(Config));
    fseek(f, (long)sizeof(Config), SEEK_SET);
    float *raw_weights = (float *)malloc(weight_bytes);
    if (!raw_weights || fread(raw_weights, 1, weight_bytes, f) != weight_bytes) {
        fprintf(stderr, "failed reading weights\n"); return 1;
    }
    fclose(f);

    // Map pointers into raw_weights (exact llama2.c layout)
    TransformerWeights w = {0};
    int head_size = cfg.dim / cfg.n_heads;
    uint64_t n_layers = (uint64_t)cfg.n_layers;
    float *ptr = raw_weights;
    w.token_embedding_table = ptr; ptr += (size_t)cfg.vocab_size * cfg.dim;
    w.rms_att_weight = ptr;        ptr += n_layers * cfg.dim;
    w.wq = ptr;                    ptr += n_layers * cfg.dim * (cfg.n_heads * head_size);
    w.wk = ptr;                    ptr += n_layers * cfg.dim * (cfg.n_kv_heads * head_size);
    w.wv = ptr;                    ptr += n_layers * cfg.dim * (cfg.n_kv_heads * head_size);
    w.wo = ptr;                    ptr += n_layers * (cfg.n_heads * head_size) * cfg.dim;
    w.rms_ffn_weight = ptr;        ptr += n_layers * cfg.dim;
    w.w1 = ptr;                    ptr += n_layers * cfg.dim * cfg.hidden_dim;
    w.w2 = ptr;                    ptr += n_layers * cfg.hidden_dim * cfg.dim;
    w.w3 = ptr;                    ptr += n_layers * cfg.dim * cfg.hidden_dim;
    w.rms_final_weight = ptr;      ptr += cfg.dim;
    ptr += (size_t)cfg.seq_len * head_size / 2; // skip legacy freq_cis_real
    ptr += (size_t)cfg.seq_len * head_size / 2; // skip legacy freq_cis_imag
    w.wcls = shared_weights ? w.token_embedding_table : ptr;

    Tokenizer tok;
    if (load_tokenizer(&tok, tok_path, cfg.vocab_size) != 0) return 1;

    // Open RX 470 8GB via direct IOKit + 4 MiB zero-copy DART Mac RAM buffer
    GpuCtx gpu;
    if (gpu_open(&gpu) != 0) {
        fprintf(stderr, "Failed to open RX 470 GPU\n");
        return 1;
    }
    gpu_init_compute_state(&gpu);

    // Upload ALL 58 MiB of FP32 weights into RX 470 GDDR5 VRAM over Thunderbolt via SDMA0 DMA!
    uint64_t vram_base = gpu.vram_start + WEIGHTS_VRAM_OFF;
    double tu0 = now_sec();
    if (gpu_sdma_upload_to_vram(&gpu, vram_base, raw_weights, weight_bytes) != 0) {
        fprintf(stderr, "SDMA weight upload failed\n");
        return 1;
    }
    double tu = now_sec() - tu0;
    fprintf(stderr, "Uploaded %.2f MiB of stories15M FP32 weights to RX 470 GDDR5 via SDMA0 in %.3f s (%.1f MB/s)\n",
            weight_bytes / (1024.0 * 1024.0), tu, (weight_bytes / 1e6) / tu);

    // Compute exact RX 470 VRAM GPU addresses for EVERY weight tensor
    #define GPU_ADDR(field) (vram_base + (uint64_t)((const uint8_t *)(field) - (const uint8_t *)raw_weights))
    w.gpu_emb       = GPU_ADDR(w.token_embedding_table);
    w.gpu_rms_att   = GPU_ADDR(w.rms_att_weight);
    w.gpu_rms_ffn   = GPU_ADDR(w.rms_ffn_weight);
    w.gpu_rms_final = GPU_ADDR(w.rms_final_weight);
    w.gpu_wq        = GPU_ADDR(w.wq);
    w.gpu_wk        = GPU_ADDR(w.wk);
    w.gpu_wv        = GPU_ADDR(w.wv);
    w.gpu_wo        = GPU_ADDR(w.wo);
    w.gpu_w1        = GPU_ADDR(w.w1);
    w.gpu_w2        = GPU_ADDR(w.w2);
    w.gpu_w3        = GPU_ADDR(w.w3);
    w.gpu_wcls      = GPU_ADDR(w.wcls);

    // Precompute RoPE [cos, sin] table [seq_len, dim/2, 2] and upload to VRAM once!
    size_t rope_bytes = (size_t)cfg.seq_len * (size_t)(cfg.dim / 2) * 2u * sizeof(float);
    float *rope_cs = (float *)malloc(rope_bytes);
    for (int pos = 0; pos < cfg.seq_len; pos++) {
        for (int i = 0; i < cfg.dim; i += 2) {
            int hd = i % head_size;
            float freq = 1.0f / powf(10000.0f, hd / (float)head_size);
            float val = pos * freq;
            size_t idx = ((size_t)pos * (size_t)(cfg.dim / 2) + (size_t)(i / 2)) * 2u;
            rope_cs[idx]     = cosf(val);
            rope_cs[idx + 1] = sinf(val);
        }
    }
    w.gpu_rope_cs = gpu.vram_start + ROPE_VRAM_OFF;
    if (gpu_sdma_upload_to_vram(&gpu, w.gpu_rope_cs, rope_cs, rope_bytes) != 0) {
        fprintf(stderr, "SDMA RoPE table upload failed\n");
        return 1;
    }
    free(rope_cs);

    // Numerical verification: run BOTH pos=0 (BOS) AND pos=1 (KV-cache + RoPE + multi-token Attention!)
    float verify_max_diff = -1.0f;
    if (do_verify) {
        RunState s_gpu, s_cpu;
        alloc_state(&s_gpu, &cfg);
        alloc_state(&s_cpu, &cfg);
        int test_tok = 1;
        for (int vpos = 0; vpos < 6; vpos++) {
            float *lg = forward(&cfg, &w, &s_gpu, &gpu, test_tok, vpos, 1);
            float *lc = forward(&cfg, &w, &s_cpu, &gpu, test_tok, vpos, 0);
            float max_diff = 0.0f;
            int worst_idx = 0;
            for (int i = 0; i < cfg.vocab_size; i++) {
                float d = fabsf(lg[i] - lc[i]);
                if (d > max_diff) { max_diff = d; worst_idx = i; }
            }
            if (max_diff > verify_max_diff) verify_max_diff = max_diff;
            int top_gpu = argmax(lg, cfg.vocab_size);
            int top_cpu = argmax(lc, cfg.vocab_size);
            fprintf(stderr, "VERIFY pos=%d tok=%d: max|GPU-CPU|=%.6g (at vocab[%d]: gpu=%.6f cpu=%.6f) top1: gpu=%d('%s') cpu=%d('%s') -> %s\n",
                    vpos, test_tok, max_diff, worst_idx, lg[worst_idx], lc[worst_idx],
                    top_gpu, tok.vocab[top_gpu], top_cpu, tok.vocab[top_cpu],
                    (max_diff < 2e-3f && top_gpu == top_cpu) ? "EXACT_MATCH_PASS" : "MISMATCH_FAIL");
            if (!(max_diff < 2e-3f && top_gpu == top_cpu)) {
                fprintf(stderr, "Aborting generation due to numerical mismatch!\n");
                return 2;
            }
            test_tok = top_gpu;
        }
        // Reset GPU counters for clean generation stats
        gpu.gemv_calls = 0; gpu.gemv_flops = 0; gpu.gemv_seconds = 0;
        gpu.submit_seconds = 0; gpu.wait_seconds = 0; gpu.wcls_wait_seconds = 0;
    }

    if (serve_mode) {
        run_serve_loop(&cfg, &w, &tok, &gpu, vram_base,
                       weight_bytes / (1024.0 * 1024.0), (weight_bytes / 1e6) / tu, verify_max_diff);
        return 0;
    }

    // Live autoregressive story generation on the RX 470 8GB!
    RunState state;
    alloc_state(&state, &cfg);
    int token = 1; // BOS
    int next = 0;
    double gen0 = now_sec();
    printf("\n--- RX 470 8GB LIVE INFERENCE (stories15M, %d tokens, greedy argmax) ---\n", steps);
    fflush(stdout);

    int generated = 0;
    for (int pos = 0; pos < steps; pos++) {
        float *logits = forward(&cfg, &w, &state, &gpu, token, pos, 1);
        next = argmax(logits, cfg.vocab_size);
        if (next == 1) break; // BOS/EOS stop
        printf("%s", decode_tok(&tok, token, next));
        fflush(stdout);
        token = next;
        generated++;
    }
    double gen_s = now_sec() - gen0;
    printf("\n--- END (%d tokens in %.2f s = %.2f tok/s | GPU GEMVs: %llu, %.3f GFLOPs total) ---\n",
           generated, gen_s, generated / gen_s,
           (unsigned long long)gpu.gemv_calls, (double)gpu.gemv_flops / 1e9);

    fprintf(stderr, "PROFILE per token (ms): total=%.2f | submit_mmio=%.2f | gpu_wait_all=%.2f (wcls=%.2f, layers=%.2f) | cpu_other=%.2f\n",
            1000.0 * gen_s / generated,
            1000.0 * gpu.submit_seconds / generated,
            1000.0 * gpu.wait_seconds / generated,
            1000.0 * gpu.wcls_wait_seconds / generated,
            1000.0 * (gpu.wait_seconds - gpu.wcls_wait_seconds) / generated,
            1000.0 * (gen_s - gpu.submit_seconds - gpu.wait_seconds) / generated);
    fprintf(stderr, "POST GRBM_STATUS=0x%08x GRBM_STATUS2=0x%08x VM_FAULT=0x%08x\n",
            gpu_rr(&gpu, GRBM_STATUS), gpu_rr(&gpu, GRBM_STATUS2), gpu_rr(&gpu, VM_CTX0_FAULT_STATUS));
    return 0;
}
