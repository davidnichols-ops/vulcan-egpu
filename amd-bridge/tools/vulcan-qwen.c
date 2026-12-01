// vulcan-qwen.c — Bare-metal GCN3 (gfx803) Qwen3-4B (Q4_0 + Q8_0) GGUF inference engine
// executing all 36 transformer layers + 151,936-vocab classifier in ONE single CP_RB0
// doorbell per token on an AMD Radeon RX 470 8GB eGPU over Thunderbolt on Apple Silicon.
//
// Features:
//   - Native GGUF v3 parser (zero external dependencies)
//   - Q4_0 -> SoA 16-byte-aligned coalesced VRAM layout; Q4_1 & Q6_K -> Q8_0 SoA repacking
//   - Bulk 2 MiB SDMA0 DMA upload (~1.8 GB/s -> 2.4 GB uploaded in ~1.4 seconds)
//   - 8 hand-assembled GCN3 shaders: GEMV_Q4_0, GEMV_Q8_0, EMBED_Q8_0, RMSNORM_HEAD,
//     ADD_RMSNORM, ROPE_NEOX128, SWIGLU, ATTN_GQA4 (32 Q heads, 8 KV heads, head_dim=128)
//   - CPU reference verifier (--verify) + CPU head-to-head benchmark (--cpu-bench)
//   - Persistent --serve JSON-lines mode for live Mac web chat UI

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <poll.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <IOKit/IOKitLib.h>
#include <CoreFoundation/CoreFoundation.h>

#include "vulcan-qwen-kernels.h"
#include "vulcan-env.h"

// ─── DEXT selectors & Polaris BAR5 offsets ───────────────────────────────────
enum {
    kReadBAR0_32 = 1, kReadRegister32 = 4, kWriteBAR0_32 = 11,
    kWriteRegister32Raw = 12, kDmaAlloc = 13, kDmaFree = 17,
};

#define SRBM_GFX_CNTL         0x0e44u
#define MC_VM_FB_LOCATION     0x2024u
#define VM_INVALIDATE_REQUEST (0x051eu * 4u)
#define VM_CTX0_FAULT_STATUS  (0x0536u * 4u)
#define HDP_INVALIDATE        0x2f30u
#define HDP_FLUSH             0x5480u
#define GRBM_CNTL             0x8000u
#define GRBM_STATUS2          0x8008u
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
#define SDMA0_GFX_RB_RPTR     0xd20cu
#define SDMA0_GFX_RB_WPTR     0xd210u

#define SDMA_OP_NOP             0u
#define SDMA_OP_COPY            1u
#define SDMA_SUBOP_COPY_LINEAR  0u
#define SDMA_OP_FENCE           5u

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
#define mmCOMPUTE_PGM_LO                 0x2e0cu
#define mmCOMPUTE_PGM_RSRC1              0x2e12u
#define mmCOMPUTE_STATIC_THREAD_MGMT_SE0 0x2e16u
#define mmCOMPUTE_USER_DATA_0            0x2e40u

// ─── Host 4 MiB Zero-Copy Buffer & RX 470 8 GiB VRAM Layout ──────────────────
#define HOST_DMA_SIZE         (4u * 1024u * 1024u)
#define HOST_GART_VA          0x00800000ULL
#define GART_TABLE_BAR0       0x0f000000u
#define PTE_SYSTEM_RWX_SNOOP  0x77ULL

#define HOST_FENCE_OFF        0x050000u
#define HOST_CP_RING_OFF      0x080000u            // 64 KiB = 16,384 dwords (fits all 36 layers!)
#define HOST_CP_RING_DWORDS   16384u
#define HOST_CP_RING_BUFSZ    13u
#define HOST_Y_OFF            0x100000u            // 1 MiB for 151,936 logits (594 KiB)
#define HOST_UPLOAD_OFF       0x100000u            // 2 MiB SDMA staging during startup
#define HOST_UPLOAD_FENCE_OFF 0x380000u

#define SDMA_RING_BAR0        0x02000000u
#define SDMA_RING_DWORDS      1024u
#define SHADER_BASE_BAR0      0x02240000u
#define SHADER_SLOT_STRIDE    0x1000u              // 4 KiB per shader

// High VRAM allocations (outside 256 MiB BAR0 window, inside full 8 GiB GDDR5 MC!)
#define QWEN_ACT_VRAM_OFF     0x10000000ULL        // 256 MiB: activations + RoPE + KV-cache (512 MiB)
#define QWEN_WEIGHTS_VRAM_OFF 0x30000000ULL        // 768 MiB: weights (~2.5 GiB -> ends at ~3.3 GiB of 8 GiB!)
#define QWEN_MAX_CTX          1024                 // matches 4096 B/head att stride in SH_ATTN_GQA4

enum {
    SH_GEMV_Q4 = 0, SH_GEMV_Q8 = 1, SH_EMBED_Q8 = 2, SH_RMSNORM_H = 3,
    SH_ADD_RMS = 4, SH_ROPE_NEOX = 5, SH_SWIGLU = 6, SH_ATTN_GQA4 = 7, SH_COUNT = 8
};

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// IEEE-754 FP16 <-> FP32 conversion (exact)
static float f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3ffu;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7f800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f; memcpy(&f, &out, 4); return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m = (m | 0x800000u) >> (1 - e);
        return (uint16_t)(s | ((m + 0x1000u) >> 13));
    } else if (e >= 31) {
        return (uint16_t)(s | 0x7c00u);
    }
    uint32_t r = (m + 0x1000u) >> 13;
    if (r == 0x400u) { r = 0; e++; }
    return (uint16_t)(s | ((uint32_t)e << 10) | r);
}

// ─── Direct IOKit RX 470 GPU Runtime ─────────────────────────────────────────
typedef struct {
    io_connect_t conn;
    uint64_t     vram_start;
    uint8_t     *host_ptr;
    uint32_t     cp_wptr;
    uint32_t     sdma_wptr_dw;
    uint32_t     fence_seq;
    uint64_t     weight_bytes_per_tok;
    double       submit_seconds;
    double       wait_seconds;
    uint64_t     tokens_done;
} GpuCtx;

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
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUserService"), &iter) != KERN_SUCCESS) return -1;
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
    if (!g->vram_start) return -1;

    uint64_t alloc_in = HOST_DMA_SIZE, alloc_out[12] = {0}; uint32_t oc = 12;
    kr = IOConnectCallScalarMethod(g->conn, kDmaAlloc, &alloc_in, 1, alloc_out, &oc);
    if (kr != KERN_SUCCESS || alloc_out[0] < HOST_DMA_SIZE || alloc_out[3] == 0) return -1;

    mach_vm_address_t addr = 0; mach_vm_size_t len = 0;
    kr = IOConnectMapMemory64(g->conn, 0, mach_task_self(), &addr, &len, kIOMapAnywhere);
    if (kr != KERN_SUCCESS || !addr || len < HOST_DMA_SIZE) return -1;
    g->host_ptr = (uint8_t *)(uintptr_t)addr;

    uint32_t seg_count = (uint32_t)alloc_out[3], mapped = 0;
    for (uint32_t s = 0; s < seg_count && s < 4; s++) {
        uint64_t seg_iova = alloc_out[4 + s * 2], seg_len = alloc_out[5 + s * 2];
        for (uint64_t p = 0; p < seg_len && mapped < (HOST_DMA_SIZE / 4096u); p += 4096u) {
            uint64_t pte = ((seg_iova + p) & 0x0000fffffffff000ULL) | PTE_SYSTEM_RWX_SNOOP;
            uint32_t pte_bar0 = GART_TABLE_BAR0 + ((uint32_t)(HOST_GART_VA / 4096ULL) + mapped) * 8u;
            gpu_wb0(g, pte_bar0, (uint32_t)pte);
            gpu_wb0(g, pte_bar0 + 4u, (uint32_t)(pte >> 32));
            mapped++;
        }
    }
    gpu_hdp_sync(g);
    gpu_wr(g, VM_INVALIDATE_REQUEST, 1); (void)gpu_rr(g, VM_INVALIDATE_REQUEST);

    gpu_wr(g, SRBM_GFX_CNTL, 0);
    gpu_wr(g, SH_MEM_CONFIG, (3u << 3) | (1u << 5) | (3u << 8));
    gpu_wr(g, SH_MEM_BASES, 0x60006000u);
    gpu_wr(g, SH_MEM_APE1_BASE, 1);
    gpu_wr(g, SH_MEM_APE1_LIMIT, 0);

    // Upload all 8 Qwen3-4B GCN3 compute shaders
    uint32_t shader[1024];
    typedef int (*ShaderBuilder)(uint32_t *);
    ShaderBuilder builders[SH_COUNT] = {
        build_gemv_q4_0_shader, build_gemv_q8_0_shader, build_embed_q8_0_shader,
        build_rmsnorm_head_shader, build_qwen_add_rmsnorm_shader,
        build_rope_neox128_shader, build_qwen_swiglu_shader, build_attn_gqa4_shader
    };
    int total_dw = 0;
    for (int s = 0; s < SH_COUNT; s++) {
        int dw = builders[s](shader);
        if (dw * 4 > (int)SHADER_SLOT_STRIDE) { fprintf(stderr, "shader %d overflow (%d dw)\n", s, dw); return -1; }
        uint32_t base = SHADER_BASE_BAR0 + (uint32_t)s * SHADER_SLOT_STRIDE;
        for (int i = 0; i < dw; i++) gpu_wb0(g, base + (uint32_t)i * 4u, shader[i]);
        total_dw += dw;
    }
    gpu_hdp_sync(g);

    // Zero-copy CP RB0 ring in Mac Host RAM (16,384 dwords = 64 KiB)
    gpu_wr(g, CP_ME_CNTL, gpu_rr(g, CP_ME_CNTL) | 0x15000000u);
    gpu_wr(g, GRBM_CNTL, 0xffu);
    uint32_t *ring = (uint32_t *)(g->host_ptr + HOST_CP_RING_OFF);
    for (uint32_t i = 0; i < HOST_CP_RING_DWORDS; i++) ring[i] = PACKET3_NOP_1DW;
    memset(g->host_ptr + HOST_FENCE_OFF, 0, 512);
    __sync_synchronize();

    uint64_t ring_va = HOST_GART_VA + HOST_CP_RING_OFF;
    uint64_t rptr_va = HOST_GART_VA + HOST_FENCE_OFF + 0x100u;
    uint64_t wpoll_va = HOST_GART_VA + HOST_FENCE_OFF + 0x108u;
    uint32_t rb_cntl = (HOST_CP_RING_BUFSZ & 0x3fu) | ((HOST_CP_RING_BUFSZ - 2u) << 8) | (3u << 15) | (1u << 22);
    gpu_wr(g, CP_RB_WPTR_DELAY, 0);
    gpu_wr(g, CP_RB_VMID, 0);
    gpu_wr(g, CP_RB0_CNTL, rb_cntl);
    gpu_wr(g, CP_RB0_CNTL, rb_cntl | 0x80000000u);
    gpu_wr(g, CP_RB0_WPTR, 0);
    gpu_wr(g, CP_RB0_RPTR_ADDR, (uint32_t)(rptr_va & 0xfffffffcu));
    gpu_wr(g, CP_RB0_RPTR_ADDR_HI, (uint32_t)((rptr_va >> 32) & 0xffu));
    gpu_wr(g, CP_RB_WPTR_POLL_LO, (uint32_t)wpoll_va);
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
    g->fence_seq = 0x2000u;

    // One-time static COMPUTE_* SH register init
    uint32_t coher_all = (1u << 18) | (1u << 22) | (1u << 23) | (1u << 27) | (1u << 29);
    uint64_t fence_va = HOST_GART_VA + HOST_FENCE_OFF;
    volatile uint32_t *fence_ptr = (volatile uint32_t *)(g->host_ptr + HOST_FENCE_OFF);
    uint32_t seq = ++g->fence_seq; *fence_ptr = 0; __sync_synchronize();
    uint32_t pkts[96]; int n = 0;
    pkts[n++] = PACKET3(PACKET3_CONTEXT_CONTROL, 1); pkts[n++] = 0x80000000u; pkts[n++] = 0x80000000u;
    pkts[n++] = PACKET3(PACKET3_ACQUIRE_MEM, 5);
    pkts[n++] = coher_all; pkts[n++] = 0xffffffffu; pkts[n++] = 0xffu; pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0x0au;
    pkts[n++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 8);
    pkts[n++] = mmCOMPUTE_START_X - SH_START;
    pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 64; pkts[n++] = 1; pkts[n++] = 1; pkts[n++] = 0; pkts[n++] = 0;
    pkts[n++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 10);
    pkts[n++] = mmCOMPUTE_PGM_LO - SH_START;
    for (int i = 0; i < 10; i++) pkts[n++] = 0;
    pkts[n++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 16);
    pkts[n++] = mmCOMPUTE_STATIC_THREAD_MGMT_SE0 - SH_START;
    pkts[n++] = 0xffffffffu; pkts[n++] = 0xffffffffu; pkts[n++] = 0;
    pkts[n++] = 0xffffffffu; pkts[n++] = 0xffffffffu;
    for (int i = 0; i < 11; i++) pkts[n++] = 0;
    pkts[n++] = PACKET3(PACKET3_WRITE_DATA, 3);
    pkts[n++] = (5u << 8) | (1u << 20);
    pkts[n++] = (uint32_t)fence_va; pkts[n++] = (uint32_t)(fence_va >> 32); pkts[n++] = seq;
    while (n % 8 != 0) pkts[n++] = PACKET3_NOP_1DW;
    for (int i = 0; i < n; i++) ring[i] = pkts[i];
    __sync_synchronize();
    g->cp_wptr = (uint32_t)n;
    gpu_wr(g, CP_RB0_WPTR, g->cp_wptr);
    double t0 = now_sec();
    while (*fence_ptr != seq) { if (now_sec() - t0 > 5.0) return -1; }

    fprintf(stderr, "VULCAN QWEN3 RX 470 ready: VRAM=0x%llx CP_RB0=HostRAM(64KiB) 8_GCN3_shaders=%d dw\n",
            (unsigned long long)g->vram_start, total_dw);
    return 0;
}

static int gpu_sdma_upload(GpuCtx *g, uint64_t dst_mc, const void *src, size_t bytes) {
    const uint8_t *p = (const uint8_t *)src;
    size_t rem = bytes;
    uint64_t dst = dst_mc;
    const size_t chunk_max = 2u * 1024u * 1024u;
    volatile uint32_t *fence_ptr = (volatile uint32_t *)(g->host_ptr + HOST_UPLOAD_FENCE_OFF);
    uint64_t src_va = HOST_GART_VA + HOST_UPLOAD_OFF;
    uint64_t fence_va = HOST_GART_VA + HOST_UPLOAD_FENCE_OFF;

    while (rem > 0) {
        size_t chunk = rem > chunk_max ? chunk_max : rem;
        memcpy(g->host_ptr + HOST_UPLOAD_OFF, p, chunk);
        uint32_t seq = ++g->fence_seq;
        *fence_ptr = 0;
        __sync_synchronize();
        uint32_t pkts[12] = {
            SDMA_OP_COPY | (SDMA_SUBOP_COPY_LINEAR << 8), (uint32_t)chunk, 0,
            (uint32_t)src_va, (uint32_t)(src_va >> 32),
            (uint32_t)dst, (uint32_t)(dst >> 32),
            SDMA_OP_NOP, SDMA_OP_FENCE,
            (uint32_t)fence_va, (uint32_t)(fence_va >> 32), seq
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
            if (now_sec() - t0 > 5.0) { fprintf(stderr, "SDMA timeout dst=0x%llx\n", (unsigned long long)dst); return -1; }
        }
        p += chunk; dst += chunk; rem -= chunk;
    }
    return 0;
}

// ─── Minimal GGUF v3 Parser + SoA Tensor Repacker ────────────────────────────
enum { GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3, GGML_Q8_0 = 8, GGML_Q6_K = 14 };

typedef struct {
    char     name[96];
    uint64_t dims[4];
    uint32_t ndims;
    uint32_t type;
    uint64_t offset;
} GgufTensor;

typedef struct {
    uint8_t   *map;
    size_t     file_sz;
    uint64_t   data_offset;
    int        n_tensors;
    GgufTensor *tensors;
    char     **vocab;
    int        vocab_size;
    int        n_layers, dim, hidden_dim, n_heads, n_kv_heads, head_dim;
    float      rope_theta, rms_eps;
    int        eos_token_id;
} GgufFile;

static uint64_t rd_u64(const uint8_t **p) { uint64_t v; memcpy(&v, *p, 8); *p += 8; return v; }
static uint32_t rd_u32(const uint8_t **p) { uint32_t v; memcpy(&v, *p, 4); *p += 4; return v; }
static float    rd_f32(const uint8_t **p) { float v;    memcpy(&v, *p, 4); *p += 4; return v; }

static void skip_gguf_val(const uint8_t **p, uint32_t t) {
    static const size_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t < 13 && sz[t]) { *p += sz[t]; return; }
    if (t == 8) { uint64_t n = rd_u64(p); *p += n; return; }
    if (t == 9) {
        uint32_t et = rd_u32(p); uint64_t cnt = rd_u64(p);
        if (et < 13 && sz[et]) { *p += cnt * sz[et]; return; }
        for (uint64_t i = 0; i < cnt; i++) skip_gguf_val(p, et);
    }
}

static int load_gguf(GgufFile *gf, const char *path) {
    memset(gf, 0, sizeof(*gf));
    gf->rope_theta = 1000000.0f;
    gf->rms_eps = 1e-6f;
    gf->eos_token_id = 151645;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st; fstat(fd, &st);
    gf->file_sz = (size_t)st.st_size;
    gf->map = mmap(NULL, gf->file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (gf->map == MAP_FAILED) { perror("mmap"); return -1; }

    const uint8_t *p = gf->map;
    if (memcmp(p, "GGUF", 4) != 0) { fprintf(stderr, "Not a GGUF file\n"); return -1; }
    p += 4;
    uint32_t ver = rd_u32(&p);
    uint64_t n_tensors = rd_u64(&p);
    uint64_t n_kv = rd_u64(&p);
    (void)ver;

    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t kl = rd_u64(&p);
        char key[128]; size_t kc = kl < 127 ? kl : 127;
        memcpy(key, p, kc); key[kc] = '\0'; p += kl;
        uint32_t vt = rd_u32(&p);
        if (strcmp(key, "qwen3.block_count") == 0) gf->n_layers = (int)rd_u32(&p);
        else if (strcmp(key, "qwen3.embedding_length") == 0) gf->dim = (int)rd_u32(&p);
        else if (strcmp(key, "qwen3.feed_forward_length") == 0) gf->hidden_dim = (int)rd_u32(&p);
        else if (strcmp(key, "qwen3.attention.head_count") == 0) gf->n_heads = (int)rd_u32(&p);
        else if (strcmp(key, "qwen3.attention.head_count_kv") == 0) gf->n_kv_heads = (int)rd_u32(&p);
        else if (strcmp(key, "qwen3.attention.key_length") == 0) gf->head_dim = (int)rd_u32(&p);
        else if (strcmp(key, "qwen3.rope.freq_base") == 0) gf->rope_theta = rd_f32(&p);
        else if (strcmp(key, "qwen3.attention.layer_norm_rms_epsilon") == 0) gf->rms_eps = rd_f32(&p);
        else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0) gf->eos_token_id = (int)rd_u32(&p);
        else if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vt == 9) {
            uint32_t et = rd_u32(&p); uint64_t cnt = rd_u64(&p); (void)et;
            gf->vocab_size = (int)cnt;
            gf->vocab = (char **)malloc((size_t)cnt * sizeof(char *));
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t sl = rd_u64(&p);
                gf->vocab[j] = (char *)malloc((size_t)sl + 1);
                memcpy(gf->vocab[j], p, (size_t)sl);
                gf->vocab[j][sl] = '\0';
                p += sl;
            }
        } else {
            skip_gguf_val(&p, vt);
        }
    }

    gf->n_tensors = (int)n_tensors;
    gf->tensors = (GgufTensor *)calloc((size_t)n_tensors, sizeof(GgufTensor));
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t nl = rd_u64(&p);
        size_t nc = nl < 95 ? nl : 95;
        memcpy(gf->tensors[i].name, p, nc); gf->tensors[i].name[nc] = '\0'; p += nl;
        gf->tensors[i].ndims = rd_u32(&p);
        for (uint32_t d = 0; d < gf->tensors[i].ndims; d++) gf->tensors[i].dims[d] = rd_u64(&p);
        gf->tensors[i].type = rd_u32(&p);
        gf->tensors[i].offset = rd_u64(&p);
    }
    size_t hdr_end = (size_t)(p - gf->map);
    gf->data_offset = (hdr_end + 31u) & ~31ULL;
    return 0;
}

static const GgufTensor *find_tensor(const GgufFile *gf, const char *name) {
    for (int i = 0; i < gf->n_tensors; i++)
        if (strcmp(gf->tensors[i].name, name) == 0) return &gf->tensors[i];
    return NULL;
}

// ─── GPT-2 Byte-Level Decoder (converts GGUF token pieces back to exact UTF-8) ─
static int gpt2_byte_map[512];
static void init_gpt2_byte_map(void) {
    for (int i = 0; i < 512; i++) gpt2_byte_map[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        int cp = printable ? b : (256 + n++);
        gpt2_byte_map[cp] = b;
    }
}

static void decode_gpt2_piece(const char *piece, char *out, size_t max_out) {
    // Special tokens like <|im_end|>, <think> stay literal
    if (piece[0] == '<' && (strstr(piece, "|>") || strcmp(piece, "<think>") == 0 || strcmp(piece, "</think>") == 0)) {
        snprintf(out, max_out, "%s", piece);
        return;
    }
    size_t j = 0;
    const unsigned char *p = (const unsigned char *)piece;
    while (*p && j + 1 < max_out) {
        int cp = 0;
        if ((*p & 0x80) == 0) { cp = *p++; }
        else if ((*p & 0xE0) == 0xC0 && p[1]) { cp = ((*p & 0x1F) << 6) | (p[1] & 0x3F); p += 2; }
        else if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) { cp = ((*p & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F); p += 3; }
        else { out[j++] = (char)*p++; continue; }
        if (cp >= 0 && cp < 512 && gpt2_byte_map[cp] >= 0) out[j++] = (char)gpt2_byte_map[cp];
        else if (cp < 128) out[j++] = (char)cp;
    }
    out[j] = '\0';
}

// ─── Tensor Repacking (GGUF -> SoA VRAM Q4_0 / Q8_0) + CPU Reference Dequant ─
typedef struct {
    int      is_q8;     // 0 = Q4_0 SoA, 1 = Q8_0 SoA
    int      cols, rows;
    uint64_t qs_vram;
    uint64_t sc_vram;
    // Host copy ONLY kept when --verify or --cpu-bench is active!
    uint8_t  *qs_host;
    uint16_t *sc_host;
} GpuMat;

typedef struct {
    GpuMat emb; // Q8_0 SoA [vocab, dim] (shared with wcls!)
    uint64_t rms_final_vram;
    float   *rms_final_host;
    uint64_t rope_cs_vram;
    struct {
        uint64_t rms_att_vram, rms_ffn_vram, q_norm_vram, k_norm_vram;
        float   *rms_att_host, *rms_ffn_host, *q_norm_host, *k_norm_host;
        GpuMat wq, wk, wv, wo, wgate, wup, wdown;
    } L[64];
} QwenModel;

static void quantize_32_to_q8_soa(const float *v, uint8_t *qs_out, uint16_t *sc_out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) { float a = fabsf(v[i]); if (a > amax) amax = a; }
    float d = amax / 127.0f;
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    *sc_out = f32_to_f16(d);
    for (int i = 0; i < 32; i++) {
        int q = (int)lrintf(v[i] * id);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        qs_out[i] = (uint8_t)(q + 128);
    }
}

static void dequant_q6_k_block(const uint8_t *blk, float *y) {
    const uint8_t *ql = blk;
    const uint8_t *qh = blk + 128;
    const int8_t  *sc = (const int8_t *)(blk + 192);
    uint16_t d16; memcpy(&d16, blk + 208, 2);
    float d = f16_to_f32(d16);
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l +  0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

static int upload_mat(GpuCtx *g, const GgufFile *gf, const char *name, GpuMat *m, uint64_t *vram_cursor, int keep_host) {
    const GgufTensor *t = find_tensor(gf, name);
    if (!t) { fprintf(stderr, "Missing tensor %s\n", name); return -1; }
    int cols = (int)t->dims[0], rows = (int)t->dims[1];
    size_t nb = (size_t)rows * (size_t)(cols / 32);
    const uint8_t *src = gf->map + gf->data_offset + t->offset;

    m->cols = cols; m->rows = rows;
    size_t qs_bytes, sc_bytes = nb * 2u;
    uint8_t *qs_buf = NULL; uint16_t *sc_buf = (uint16_t *)malloc(sc_bytes);

    if (t->type == GGML_Q4_0) {
        m->is_q8 = 0;
        qs_bytes = nb * 16u;
        qs_buf = (uint8_t *)malloc(qs_bytes);
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *blk = src + i * 18u;
            memcpy(&sc_buf[i], blk, 2);
            memcpy(qs_buf + i * 16u, blk + 2, 16);
        }
    } else if (t->type == GGML_Q4_1) {
        m->is_q8 = 1;
        qs_bytes = nb * 32u;
        qs_buf = (uint8_t *)malloc(qs_bytes);
        float tmp[32];
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *blk = src + i * 20u;
            uint16_t d16, m16; memcpy(&d16, blk, 2); memcpy(&m16, blk + 2, 2);
            float d = f16_to_f32(d16), mn = f16_to_f32(m16);
            for (int j = 0; j < 16; j++) {
                tmp[j]      = (float)(blk[4 + j] & 0x0f) * d + mn;
                tmp[j + 16] = (float)(blk[4 + j] >> 4)   * d + mn;
            }
            quantize_32_to_q8_soa(tmp, qs_buf + i * 32u, &sc_buf[i]);
        }
    } else if (t->type == GGML_Q6_K) {
        m->is_q8 = 1;
        qs_bytes = nb * 32u;
        qs_buf = (uint8_t *)malloc(qs_bytes);
        size_t n_k = nb / 8u; // 256 weights per Q6_K block = 8 x 32-weight Q8_0 blocks
        float tmp[256];
        for (size_t k = 0; k < n_k; k++) {
            dequant_q6_k_block(src + k * 210u, tmp);
            for (int sub = 0; sub < 8; sub++) {
                size_t bi = k * 8u + (size_t)sub;
                quantize_32_to_q8_soa(tmp + sub * 32, qs_buf + bi * 32u, &sc_buf[bi]);
            }
        }
    } else {
        fprintf(stderr, "Unsupported tensor %s type %u\n", name, t->type);
        free(sc_buf); return -1;
    }

    if (g) {
        *vram_cursor = (*vram_cursor + 255ULL) & ~255ULL;
        m->qs_vram = *vram_cursor;
        if (gpu_sdma_upload(g, m->qs_vram, qs_buf, qs_bytes) != 0) return -1;
        *vram_cursor += (qs_bytes + 255ULL) & ~255ULL;

        m->sc_vram = *vram_cursor;
        if (gpu_sdma_upload(g, m->sc_vram, sc_buf, sc_bytes) != 0) return -1;
        *vram_cursor += (sc_bytes + 255ULL) & ~255ULL;
        g->weight_bytes_per_tok += qs_bytes + sc_bytes;
    }

    if (keep_host) { m->qs_host = qs_buf; m->sc_host = sc_buf; }
    else { free(qs_buf); free(sc_buf); }
    return 0;
}

static int upload_f32_vec(GpuCtx *g, const GgufFile *gf, const char *name, uint64_t *vram_out, float **host_out, uint64_t *vram_cursor, int keep_host) {
    const GgufTensor *t = find_tensor(gf, name);
    if (!t || t->type != GGML_F32) { fprintf(stderr, "Missing F32 tensor %s\n", name); return -1; }
    size_t bytes = (size_t)t->dims[0] * sizeof(float);
    const float *src = (const float *)(gf->map + gf->data_offset + t->offset);
    if (g) {
        *vram_cursor = (*vram_cursor + 255ULL) & ~255ULL;
        *vram_out = *vram_cursor;
        if (gpu_sdma_upload(g, *vram_out, src, bytes) != 0) return -1;
        *vram_cursor += (bytes + 255ULL) & ~255ULL;
    }
    if (keep_host) { *host_out = (float *)malloc(bytes); memcpy(*host_out, src, bytes); }
    return 0;
}

// ─── Full-GPU 1-Doorbell 36-Layer Qwen3-4B Forward Pass ──────────────────────
typedef struct { uint32_t *ring; uint32_t wptr; uint64_t vram_start; int cur_sh; } CmdBuf;
static inline void cb_w(CmdBuf *cb, uint32_t dw) {
    cb->ring[cb->wptr & (HOST_CP_RING_DWORDS - 1u)] = dw;
    cb->wptr = (cb->wptr + 1u) & (HOST_CP_RING_DWORDS - 1u);
}
static void cb_bind(CmdBuf *cb, int s) {
    if (cb->cur_sh == s) return;
    static const uint32_t r1[SH_COUNT] = {
        10u | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_GEMV_Q4:   44 VGPR, 24 SGPR (2-row reuse!)
        10u | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_GEMV_Q8:   44 VGPR, 24 SGPR (2-row reuse!)
        2u | (1u << 6) | (0xc0u << 12) | (1u << 21), // SH_EMBED_Q8:  12 VGPR, 16 SGPR
        3u | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_RMSNORM_H: 16 VGPR, 24 SGPR
        3u | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_ADD_RMS:   16 VGPR, 24 SGPR
        3u | (1u << 6) | (0xc0u << 12) | (1u << 21), // SH_ROPE_NEOX: 16 VGPR, 16 SGPR
        2u | (1u << 6) | (0xc0u << 12) | (1u << 21), // SH_SWIGLU:    12 VGPR, 16 SGPR
        6u | (3u << 6) | (0xc0u << 12) | (1u << 21), // SH_ATTN_GQA4: 28 VGPR, 32 SGPR
    };
    static const uint32_t r2[SH_COUNT] = {
        (10u << 1) | (1u << 7), (10u << 1) | (1u << 7), (8u << 1) | (1u << 7), (10u << 1) | (1u << 7),
        (12u << 1) | (1u << 7), (6u << 1) | (1u << 7),  (6u << 1) | (1u << 7), (14u << 1) | (1u << 7),
    };
    uint64_t mc = cb->vram_start + SHADER_BASE_BAR0 + (uint64_t)s * SHADER_SLOT_STRIDE;
    cb_w(cb, PACKET3_COMPUTE(PACKET3_SET_SH_REG, 2)); cb_w(cb, mmCOMPUTE_PGM_LO - SH_START);
    cb_w(cb, (uint32_t)(mc >> 8)); cb_w(cb, (uint32_t)(mc >> 40));
    cb_w(cb, PACKET3_COMPUTE(PACKET3_SET_SH_REG, 2)); cb_w(cb, mmCOMPUTE_PGM_RSRC1 - SH_START);
    cb_w(cb, r1[s]); cb_w(cb, r2[s]);
    cb->cur_sh = s;
}
static void cb_disp(CmdBuf *cb, int s, uint32_t gx, const uint32_t *ud, int n_ud) {
    cb_bind(cb, s);
    cb_w(cb, PACKET3_COMPUTE(PACKET3_SET_SH_REG, (uint32_t)n_ud));
    cb_w(cb, mmCOMPUTE_USER_DATA_0 - SH_START);
    for (int i = 0; i < n_ud; i++) cb_w(cb, ud[i]);
    cb_w(cb, PACKET3_COMPUTE(PACKET3_DISPATCH_DIRECT, 3));
    cb_w(cb, gx); cb_w(cb, 1); cb_w(cb, 1); cb_w(cb, 0x5u);
}
static void cb_gemv(CmdBuf *cb, const GpuMat *m, uint64_t x_va, uint64_t y_va) {
    uint32_t ud[10] = {
        (uint32_t)m->qs_vram, (uint32_t)(m->qs_vram >> 32),
        (uint32_t)m->sc_vram, (uint32_t)(m->sc_vram >> 32),
        (uint32_t)x_va, (uint32_t)(x_va >> 32),
        (uint32_t)y_va, (uint32_t)(y_va >> 32),
        (uint32_t)m->rows, (uint32_t)(m->cols / 32)
    };
    cb_disp(cb, m->is_q8 ? SH_GEMV_Q8 : SH_GEMV_Q4, (uint32_t)((m->rows + 7) / 8), ud, 10);
}
static void cb_sync_l1(CmdBuf *cb) {
    cb_w(cb, PACKET3(PACKET3_EVENT_WRITE, 0)); cb_w(cb, 0x0407u);
    cb_w(cb, PACKET3(PACKET3_ACQUIRE_MEM, 5));
    cb_w(cb, (1u << 22)); cb_w(cb, 0xffffffffu); cb_w(cb, 0xffu); cb_w(cb, 0); cb_w(cb, 0); cb_w(cb, 0x0au);
}

static float *gpu_forward_qwen(const GgufFile *gf, const QwenModel *m, GpuCtx *g, float *logits_out, int token, int pos) {
    int dim = gf->dim, hd = gf->head_dim, kv_dim = gf->n_kv_heads * hd;
    int q_dim = gf->n_heads * hd, hdim = gf->hidden_dim;

    uint64_t act   = g->vram_start + QWEN_ACT_VRAM_OFF;
    uint64_t v_x   = act + 0x000000ULL;
    uint64_t v_xb  = act + 0x010000ULL;
    uint64_t v_xb2 = act + 0x020000ULL;
    uint64_t v_hb  = act + 0x040000ULL;
    uint64_t v_hb2 = act + 0x080000ULL;
    uint64_t v_q   = act + 0x0c0000ULL;
    uint64_t v_att = act + 0x100000ULL; // 32 heads * 4096 B = 128 KiB
    uint64_t v_kc  = act + 0x200000ULL; // 36 * 1024 * 1024 * 4 = 144 MiB
    uint64_t v_vc  = act + 0x10000000ULL; // +256 MiB: 144 MiB

    uint64_t y_host_va = HOST_GART_VA + HOST_Y_OFF;
    uint64_t fence_va  = HOST_GART_VA + HOST_FENCE_OFF;
    volatile uint32_t *fence_ptr = (volatile uint32_t *)(g->host_ptr + HOST_FENCE_OFF);
    uint32_t seq = ++g->fence_seq; *fence_ptr = 0; __sync_synchronize();

    uint32_t inv_dim = f32_bits(1.0f / (float)dim);
    uint32_t inv_hd  = f32_bits(1.0f / (float)hd);
    uint32_t eps_b   = f32_bits(gf->rms_eps);
    uint32_t inv_shd = f32_bits(1.0f / sqrtf((float)hd));
    uint64_t rope_pos = m->rope_cs_vram + (uint64_t)pos * 512ULL; // 64 cos + 64 sin = 512 B

    double t_sub0 = now_sec();
    CmdBuf cb = { (uint32_t *)(g->host_ptr + HOST_CP_RING_OFF), g->cp_wptr, g->vram_start, -1 };

    // 0. Dequantize token embedding row (Q8_0 SoA) -> v_x, then Layer 0 RMSNorm -> v_xb
    uint64_t nb_emb = (uint64_t)(dim / 32);
    uint64_t emb_qs = m->emb.qs_vram + (uint64_t)token * nb_emb * 32ULL;
    uint64_t emb_sc = m->emb.sc_vram + (uint64_t)token * nb_emb * 2ULL;
    uint32_t ud_emb[8] = { (uint32_t)emb_qs, (uint32_t)(emb_qs >> 32), (uint32_t)emb_sc, (uint32_t)(emb_sc >> 32), (uint32_t)v_x, (uint32_t)(v_x >> 32), (uint32_t)dim, 0 };
    cb_disp(&cb, SH_EMBED_Q8, (uint32_t)((dim + 63) / 64), ud_emb, 8);
    cb_sync_l1(&cb);

    uint32_t ud_rn0[10] = { (uint32_t)v_x, (uint32_t)(v_x >> 32), (uint32_t)m->L[0].rms_att_vram, (uint32_t)(m->L[0].rms_att_vram >> 32), (uint32_t)v_xb, (uint32_t)(v_xb >> 32), (uint32_t)dim, inv_dim, eps_b, 0 };
    cb_disp(&cb, SH_RMSNORM_H, 1, ud_rn0, 10);
    cb_sync_l1(&cb);

    for (int l = 0; l < gf->n_layers; l++) {
        uint64_t loff_b = (uint64_t)l * (uint64_t)QWEN_MAX_CTX * (uint64_t)kv_dim * 4ULL;
        uint64_t k_cur = v_kc + loff_b + (uint64_t)pos * (uint64_t)kv_dim * 4ULL;
        uint64_t v_cur = v_vc + loff_b + (uint64_t)pos * (uint64_t)kv_dim * 4ULL;

        // 1. Concurrent Q, K, V GEMVs (K, V straight into VRAM KV cache!)
        cb_gemv(&cb, &m->L[l].wq, v_xb, v_q);
        cb_gemv(&cb, &m->L[l].wk, v_xb, k_cur);
        cb_gemv(&cb, &m->L[l].wv, v_xb, v_cur);
        cb_sync_l1(&cb);

        // 2. Qwen3 per-head Q & K RMSNorm in-place (32 heads for Q, 8 heads for K!)
        uint32_t ud_qn[10] = { (uint32_t)v_q, (uint32_t)(v_q >> 32), (uint32_t)m->L[l].q_norm_vram, (uint32_t)(m->L[l].q_norm_vram >> 32), (uint32_t)v_q, (uint32_t)(v_q >> 32), (uint32_t)hd, inv_hd, eps_b, 0 };
        uint32_t ud_kn[10] = { (uint32_t)k_cur, (uint32_t)(k_cur >> 32), (uint32_t)m->L[l].k_norm_vram, (uint32_t)(m->L[l].k_norm_vram >> 32), (uint32_t)k_cur, (uint32_t)(k_cur >> 32), (uint32_t)hd, inv_hd, eps_b, 0 };
        cb_disp(&cb, SH_RMSNORM_H, (uint32_t)gf->n_heads, ud_qn, 10);
        cb_disp(&cb, SH_RMSNORM_H, (uint32_t)gf->n_kv_heads, ud_kn, 10);
        cb_sync_l1(&cb);

        // 3. Qwen3 NeoX half-split RoPE on Q (32 waves) and K_cur (8 waves)
        uint32_t ud_rq[6] = { (uint32_t)v_q, (uint32_t)(v_q >> 32), (uint32_t)rope_pos, (uint32_t)(rope_pos >> 32), 0, 0 };
        uint32_t ud_rk[6] = { (uint32_t)k_cur, (uint32_t)(k_cur >> 32), (uint32_t)rope_pos, (uint32_t)(rope_pos >> 32), 0, 0 };
        cb_disp(&cb, SH_ROPE_NEOX, (uint32_t)gf->n_heads, ud_rq, 6);
        cb_disp(&cb, SH_ROPE_NEOX, (uint32_t)gf->n_kv_heads, ud_rk, 6);
        cb_sync_l1(&cb);

        // 4. 4:1 GQA Attention (32 wavefronts -> writes v_xb [q_dim=4096])
        uint64_t kc_l = v_kc + loff_b, vc_l = v_vc + loff_b;
        uint32_t ud_att[14] = {
            (uint32_t)v_q, (uint32_t)(v_q >> 32),
            (uint32_t)kc_l, (uint32_t)(kc_l >> 32),
            (uint32_t)vc_l, (uint32_t)(vc_l >> 32),
            (uint32_t)v_xb, (uint32_t)(v_xb >> 32),
            (uint32_t)v_att, (uint32_t)(v_att >> 32),
            (uint32_t)(pos + 1), (uint32_t)hd, (uint32_t)kv_dim, inv_shd
        };
        cb_disp(&cb, SH_ATTN_GQA4, (uint32_t)gf->n_heads, ud_att, 14);
        cb_sync_l1(&cb);

        // 5. Wo [2560, 4096] -> v_xb2, then FUSED ResAdd + FFN RMSNorm -> v_xb
        (void)q_dim;
        cb_gemv(&cb, &m->L[l].wo, v_xb, v_xb2);
        cb_sync_l1(&cb);

        uint32_t ud_ar1[12] = {
            (uint32_t)v_x, (uint32_t)(v_x >> 32),
            (uint32_t)v_xb2, (uint32_t)(v_xb2 >> 32),
            (uint32_t)m->L[l].rms_ffn_vram, (uint32_t)(m->L[l].rms_ffn_vram >> 32),
            (uint32_t)v_xb, (uint32_t)(v_xb >> 32),
            (uint32_t)dim, inv_dim, eps_b, 0
        };
        cb_disp(&cb, SH_ADD_RMS, 1, ud_ar1, 12);
        cb_sync_l1(&cb);

        // 6. Concurrent Wgate & Wup [9728, 2560] -> v_hb, v_hb2
        cb_gemv(&cb, &m->L[l].wgate, v_xb, v_hb);
        cb_gemv(&cb, &m->L[l].wup,   v_xb, v_hb2);
        cb_sync_l1(&cb);

        // 7. SwiGLU -> v_hb
        uint32_t ud_sw[6] = { (uint32_t)v_hb, (uint32_t)(v_hb >> 32), (uint32_t)v_hb2, (uint32_t)(v_hb2 >> 32), (uint32_t)hdim, 0 };
        cb_disp(&cb, SH_SWIGLU, (uint32_t)((hdim + 63) / 64), ud_sw, 6);
        cb_sync_l1(&cb);

        // 8. Wdown [2560, 9728] -> v_xb2, then FUSED ResAdd + Next (or Final) RMSNorm -> v_xb
        cb_gemv(&cb, &m->L[l].wdown, v_hb, v_xb2);
        cb_sync_l1(&cb);

        uint64_t next_rms = (l + 1 < gf->n_layers) ? m->L[l + 1].rms_att_vram : m->rms_final_vram;
        uint32_t ud_ar2[12] = {
            (uint32_t)v_x, (uint32_t)(v_x >> 32),
            (uint32_t)v_xb2, (uint32_t)(v_xb2 >> 32),
            (uint32_t)next_rms, (uint32_t)(next_rms >> 32),
            (uint32_t)v_xb, (uint32_t)(v_xb >> 32),
            (uint32_t)dim, inv_dim, eps_b, 0
        };
        cb_disp(&cb, SH_ADD_RMS, 1, ud_ar2, 12);
        cb_sync_l1(&cb);
    }

    // 9. Final 151,936 x 2560 Q8_0 classifier -> directly to zero-copy Mac Host RAM!
    cb_gemv(&cb, &m->emb, v_xb, y_host_va);

    // Final CS_PARTIAL_FLUSH + full L2 flush + ONE single completion fence!
    uint32_t coher_all = (1u << 18) | (1u << 22) | (1u << 23) | (1u << 27) | (1u << 29);
    cb_w(&cb, PACKET3(PACKET3_EVENT_WRITE, 0)); cb_w(&cb, 0x0407u);
    cb_w(&cb, PACKET3(PACKET3_ACQUIRE_MEM, 5));
    cb_w(&cb, coher_all); cb_w(&cb, 0xffffffffu); cb_w(&cb, 0xffu); cb_w(&cb, 0); cb_w(&cb, 0); cb_w(&cb, 0x0au);
    cb_w(&cb, PACKET3(PACKET3_WRITE_DATA, 3));
    cb_w(&cb, (5u << 8) | (1u << 20));
    cb_w(&cb, (uint32_t)fence_va); cb_w(&cb, (uint32_t)(fence_va >> 32)); cb_w(&cb, seq);
    while (cb.wptr & 7u) cb_w(&cb, PACKET3_NOP_1DW);

    // ONE SINGLE DOORBELL for all 36 layers + 151,936 classifier!
    __sync_synchronize();
    g->cp_wptr = cb.wptr;
    gpu_wr(g, CP_RB0_WPTR, g->cp_wptr);

    double wait0 = now_sec();
    g->submit_seconds += (wait0 - t_sub0);
    while (*fence_ptr != seq) {
        if (now_sec() - wait0 > 10.0) {
            fprintf(stderr, "GPU Qwen3 timeout pos=%d rptr=%u wptr=%u grbm=0x%x fault=0x%x\n",
                    pos, gpu_rr(g, CP_RB0_RPTR), g->cp_wptr, gpu_rr(g, GRBM_STATUS), gpu_rr(g, VM_CTX0_FAULT_STATUS));
            exit(3);
        }
    }
    g->wait_seconds += (now_sec() - wait0);
    g->tokens_done++;
    __sync_synchronize();

    memcpy(logits_out, g->host_ptr + HOST_Y_OFF, (size_t)gf->vocab_size * sizeof(float));
    return logits_out;
}

// ─── CPU Reference Implementation (for numerical verification + M4 CPU benchmark) ──
static void cpu_rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) o[i] = w[i] * (ss * x[i]);
}

static int g_cpu_threads = 1;

typedef struct {
    float *y; const float *x; const GpuMat *m; int r0, r1;
} CpuGemvSlice;

static void *cpu_gemv_worker(void *arg) {
    CpuGemvSlice *s = (CpuGemvSlice *)arg;
    const GpuMat *m = s->m;
    const float *x = s->x;
    float *y = s->y;
    int nb = m->cols / 32;
    if (!m->is_q8) {
        for (int r = s->r0; r < s->r1; r++) {
            float acc = 0.0f;
            const uint8_t  *qs = m->qs_host + (size_t)r * (size_t)nb * 16u;
            const uint16_t *sc = m->sc_host + (size_t)r * (size_t)nb;
            for (int b = 0; b < nb; b++) {
                float d = f16_to_f32(sc[b]);
                const uint8_t *q = qs + (size_t)b * 16u;
                const float *xb = x + (size_t)b * 32u;
                float dot = 0.0f;
                for (int j = 0; j < 16; j++) {
                    dot += (float)((int)(q[j] & 0x0f) - 8) * xb[j];
                    dot += (float)((int)(q[j] >> 4)   - 8) * xb[j + 16];
                }
                acc += d * dot;
            }
            y[r] = acc;
        }
    } else {
        for (int r = s->r0; r < s->r1; r++) {
            float acc = 0.0f;
            const uint8_t  *qs = m->qs_host + (size_t)r * (size_t)nb * 32u;
            const uint16_t *sc = m->sc_host + (size_t)r * (size_t)nb;
            for (int b = 0; b < nb; b++) {
                float d = f16_to_f32(sc[b]);
                const uint8_t *q = qs + (size_t)b * 32u;
                const float *xb = x + (size_t)b * 32u;
                float dot = 0.0f;
                for (int j = 0; j < 32; j++) dot += (float)((int)q[j] - 128) * xb[j];
                acc += d * dot;
            }
            y[r] = acc;
        }
    }
    return NULL;
}

static void cpu_gemv_soa(float *y, const float *x, const GpuMat *m) {
    int nt = g_cpu_threads;
    if (nt <= 1 || m->rows < 256) {
        CpuGemvSlice sl = { y, x, m, 0, m->rows };
        cpu_gemv_worker(&sl);
        return;
    }
    if (nt > 16) nt = 16;
    pthread_t th[16];
    CpuGemvSlice sl[16];
    int chunk = (m->rows + nt - 1) / nt;
    int launched = 0;
    for (int t = 0; t < nt; t++) {
        int r0 = t * chunk, r1 = r0 + chunk;
        if (r0 >= m->rows) break;
        if (r1 > m->rows) r1 = m->rows;
        sl[t] = (CpuGemvSlice){ y, x, m, r0, r1 };
        pthread_create(&th[t], NULL, cpu_gemv_worker, &sl[t]);
        launched++;
    }
    for (int t = 0; t < launched; t++) pthread_join(th[t], NULL);
}

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2, *q, *att, *kc, *vc, *logits, *rope_cs;
} CpuState;

static void alloc_cpu_state(CpuState *s, const GgufFile *gf) {
    int kv_dim = gf->n_kv_heads * gf->head_dim;
    int q_dim  = gf->n_heads * gf->head_dim;
    s->x   = calloc((size_t)gf->dim, 4);
    s->xb  = calloc((size_t)(q_dim > gf->dim ? q_dim : gf->dim), 4);
    s->xb2 = calloc((size_t)gf->dim, 4);
    s->hb  = calloc((size_t)gf->hidden_dim, 4);
    s->hb2 = calloc((size_t)gf->hidden_dim, 4);
    s->q   = calloc((size_t)q_dim, 4);
    s->att = calloc((size_t)gf->n_heads * QWEN_MAX_CTX, 4);
    s->kc  = calloc((size_t)gf->n_layers * QWEN_MAX_CTX * (size_t)kv_dim, 4);
    s->vc  = calloc((size_t)gf->n_layers * QWEN_MAX_CTX * (size_t)kv_dim, 4);
    s->logits = calloc((size_t)gf->vocab_size, 4);
}

static float *cpu_forward_qwen(const GgufFile *gf, const QwenModel *m, CpuState *s, int token, int pos) {
    int dim = gf->dim, hd = gf->head_dim, kv_dim = gf->n_kv_heads * hd;
    int kv_mul = gf->n_heads / gf->n_kv_heads;
    int nb = dim / 32;
    const uint8_t  *eqs = m->emb.qs_host + (size_t)token * (size_t)nb * 32u;
    const uint16_t *esc = m->emb.sc_host + (size_t)token * (size_t)nb;
    for (int b = 0; b < nb; b++) {
        float d = f16_to_f32(esc[b]);
        for (int j = 0; j < 32; j++) s->x[b * 32 + j] = (float)((int)eqs[b * 32 + j] - 128) * d;
    }
    const float *cs = s->rope_cs + (size_t)pos * 128u; // 64 cos + 64 sin
    for (int l = 0; l < gf->n_layers; l++) {
        cpu_rmsnorm(s->xb, s->x, m->L[l].rms_att_host, dim, gf->rms_eps);
        size_t loff = (size_t)l * QWEN_MAX_CTX * (size_t)kv_dim;
        float *k_cur = s->kc + loff + (size_t)pos * (size_t)kv_dim;
        float *v_cur = s->vc + loff + (size_t)pos * (size_t)kv_dim;
        cpu_gemv_soa(s->q, s->xb, &m->L[l].wq);
        cpu_gemv_soa(k_cur, s->xb, &m->L[l].wk);
        cpu_gemv_soa(v_cur, s->xb, &m->L[l].wv);
        for (int h = 0; h < gf->n_heads; h++)
            cpu_rmsnorm(s->q + h * hd, s->q + h * hd, m->L[l].q_norm_host, hd, gf->rms_eps);
        for (int h = 0; h < gf->n_kv_heads; h++)
            cpu_rmsnorm(k_cur + h * hd, k_cur + h * hd, m->L[l].k_norm_host, hd, gf->rms_eps);
        for (int h = 0; h < gf->n_heads; h++) {
            float *qh = s->q + h * hd;
            for (int d = 0; d < hd / 2; d++) {
                float c = cs[d], si = cs[d + hd / 2];
                float x0 = qh[d], x1 = qh[d + hd / 2];
                qh[d] = x0 * c - x1 * si; qh[d + hd / 2] = x0 * si + x1 * c;
            }
        }
        for (int h = 0; h < gf->n_kv_heads; h++) {
            float *kh = k_cur + h * hd;
            for (int d = 0; d < hd / 2; d++) {
                float c = cs[d], si = cs[d + hd / 2];
                float x0 = kh[d], x1 = kh[d + hd / 2];
                kh[d] = x0 * c - x1 * si; kh[d + hd / 2] = x0 * si + x1 * c;
            }
        }
        float inv_s = 1.0f / sqrtf((float)hd);
        for (int h = 0; h < gf->n_heads; h++) {
            float *qh = s->q + h * hd, *att = s->att + h * QWEN_MAX_CTX;
            float maxv = -1e30f;
            for (int t = 0; t <= pos; t++) {
                float *kh = s->kc + loff + (size_t)t * (size_t)kv_dim + (h / kv_mul) * hd;
                float sc = 0.0f; for (int d = 0; d < hd; d++) sc += qh[d] * kh[d];
                sc *= inv_s; att[t] = sc; if (sc > maxv) maxv = sc;
            }
            float sum = 0.0f;
            for (int t = 0; t <= pos; t++) { att[t] = expf(att[t] - maxv); sum += att[t]; }
            float inv_sum = 1.0f / sum;
            float *xbh = s->xb + h * hd;
            memset(xbh, 0, (size_t)hd * 4u);
            for (int t = 0; t <= pos; t++) {
                float *vh = s->vc + loff + (size_t)t * (size_t)kv_dim + (h / kv_mul) * hd;
                float a = att[t] * inv_sum;
                for (int d = 0; d < hd; d++) xbh[d] += a * vh[d];
            }
        }
        cpu_gemv_soa(s->xb2, s->xb, &m->L[l].wo);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];
        cpu_rmsnorm(s->xb, s->x, m->L[l].rms_ffn_host, dim, gf->rms_eps);
        cpu_gemv_soa(s->hb, s->xb, &m->L[l].wgate);
        cpu_gemv_soa(s->hb2, s->xb, &m->L[l].wup);
        for (int i = 0; i < gf->hidden_dim; i++) {
            float v = s->hb[i]; s->hb[i] = (v / (1.0f + expf(-v))) * s->hb2[i];
        }
        cpu_gemv_soa(s->xb2, s->hb, &m->L[l].wdown);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];
    }
    cpu_rmsnorm(s->xb, s->x, m->rms_final_host, dim, gf->rms_eps);
    cpu_gemv_soa(s->logits, s->xb, &m->emb);
    return s->logits;
}

// ─── Sampler + JSON helpers ──────────────────────────────────────────────────
typedef struct { float prob; int index; } ProbIndex;
static uint32_t rng_u32(uint64_t *st) { *st ^= *st >> 12; *st ^= *st << 25; *st ^= *st >> 27; return (uint32_t)((*st * 0x2545F4914F6CDD1DULL) >> 32); }
static float rng_f32(uint64_t *st) { return (rng_u32(st) >> 8) / 16777216.0f; }
static int cmp_pd(const void *a, const void *b) { float pa = ((const ProbIndex*)a)->prob, pb = ((const ProbIndex*)b)->prob; return (pa > pb) ? -1 : (pa < pb); }
static int argmax_f(const float *v, int n) { int b = 0; float bv = v[0]; for (int i = 1; i < n; i++) if (v[i] > bv) { bv = v[i]; b = i; } return b; }

static int sample_tok(float *logits, int vocab_size, float temp, float topp, uint64_t *rng, ProbIndex *pi) {
    if (temp <= 0.0f) return argmax_f(logits, vocab_size);
    float maxv = logits[0];
    for (int i = 1; i < vocab_size; i++) if (logits[i] > maxv) maxv = logits[i];
    float sum = 0.0f;
    for (int i = 0; i < vocab_size; i++) { logits[i] = expf((logits[i] - maxv) / temp); sum += logits[i]; }
    for (int i = 0; i < vocab_size; i++) logits[i] /= sum;
    float coin = rng_f32(rng);
    int n0 = 0; float cutoff = (1.0f - topp) / (float)(vocab_size - 1);
    for (int i = 0; i < vocab_size; i++) if (logits[i] >= cutoff) { pi[n0].index = i; pi[n0].prob = logits[i]; n0++; }
    qsort(pi, (size_t)n0, sizeof(ProbIndex), cmp_pd);
    float cum = 0.0f; int last = n0 - 1;
    for (int i = 0; i < n0; i++) { cum += pi[i].prob; if (cum > topp) { last = i; break; } }
    float r = coin * cum, cdf = 0.0f;
    for (int i = 0; i <= last; i++) { cdf += pi[i].prob; if (r < cdf) return pi[i].index; }
    return pi[last].index;
}

static void print_json_str(FILE *out, const char *s) {
    fputc('"', out);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"') fputs("\\\"", out); else if (*p == '\\') fputs("\\\\", out);
        else if (*p == '\n') fputs("\\n", out); else if (*p == '\r') fputs("\\r", out);
        else if (*p == '\t') fputs("\\t", out); else if (*p < 0x20) fprintf(out, "\\u%04x", *p);
        else fputc(*p, out);
    }
    fputc('"', out);
}

static int check_stop_stdin(void) {
    struct pollfd pfd = { STDIN_FILENO, POLLIN, 0 };
    if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
        char buf[64];
        if (fgets(buf, sizeof(buf), stdin) && strncmp(buf, "STOP", 4) == 0) return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    init_gpt2_byte_map();
    int serve_mode = 0, do_verify = 0, cpu_bench = 0, max_tokens = 64;
    float temp = 0.0f, topp = 0.9f;
    char def_gguf[PATH_MAX];
    const char *gguf_path = vulcan_env_path(def_gguf, sizeof(def_gguf), "amd-bridge/models/Qwen3-4B-Q4_0.gguf");
    const char *prompt_ids_arg = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--serve") == 0) serve_mode = 1;
        else if (strcmp(argv[i], "--verify") == 0) do_verify = 1;
        else if (strcmp(argv[i], "--cpu-bench") == 0) cpu_bench = 1;
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) g_cpu_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--ids") == 0 && i + 1 < argc) prompt_ids_arg = argv[++i];
        else if (argv[i][0] != '-') gguf_path = argv[i];
    }

    GgufFile gf;
    if (load_gguf(&gf, gguf_path) != 0) return 1;
    fprintf(stderr, "GGUF loaded: Qwen3-4B layers=%d dim=%d hidden=%d heads=%d/%d hd=%d vocab=%d rope=%.0f eps=%g\n",
            gf.n_layers, gf.dim, gf.hidden_dim, gf.n_heads, gf.n_kv_heads, gf.head_dim, gf.vocab_size, gf.rope_theta, gf.rms_eps);

    GpuCtx gpu;
    GpuCtx *gptr = NULL;
    if (!cpu_bench) {
        if (gpu_open(&gpu) != 0) { fprintf(stderr, "Failed to open RX 470\n"); return 1; }
        gptr = &gpu;
    }

    QwenModel model;
    memset(&model, 0, sizeof(model));
    int keep_host = (do_verify || cpu_bench) ? 1 : 0;

    // Precompute NeoX RoPE table [QWEN_MAX_CTX, 128] = 64 cos + 64 sin per position
    size_t rope_bytes = (size_t)QWEN_MAX_CTX * (size_t)gf.head_dim * sizeof(float);
    float *rope_cs = (float *)malloc(rope_bytes);
    for (int pos = 0; pos < QWEN_MAX_CTX; pos++) {
        for (int d = 0; d < gf.head_dim / 2; d++) {
            float freq = 1.0f / powf(gf.rope_theta, (2.0f * (float)d) / (float)gf.head_dim);
            float val = (float)pos * freq;
            rope_cs[pos * gf.head_dim + d]                    = cosf(val);
            rope_cs[pos * gf.head_dim + d + gf.head_dim / 2]  = sinf(val);
        }
    }

    double tu0 = now_sec();
    uint64_t vram_cur = gptr ? (gpu.vram_start + QWEN_WEIGHTS_VRAM_OFF) : 0;
    if (gptr) {
        model.rope_cs_vram = gpu.vram_start + QWEN_ACT_VRAM_OFF + 0x180000ULL;
        if (gpu_sdma_upload(gptr, model.rope_cs_vram, rope_cs, rope_bytes) != 0) return 1;
    }
    if (upload_mat(gptr, &gf, "token_embd.weight", &model.emb, &vram_cur, keep_host) != 0) return 1;
    if (upload_f32_vec(gptr, &gf, "output_norm.weight", &model.rms_final_vram, &model.rms_final_host, &vram_cur, keep_host) != 0) return 1;

    for (int l = 0; l < gf.n_layers; l++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);
        if (upload_f32_vec(gptr, &gf, nm, &model.L[l].rms_att_vram, &model.L[l].rms_att_host, &vram_cur, keep_host) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", l);
        if (upload_f32_vec(gptr, &gf, nm, &model.L[l].rms_ffn_vram, &model.L[l].rms_ffn_host, &vram_cur, keep_host) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", l);
        if (upload_f32_vec(gptr, &gf, nm, &model.L[l].q_norm_vram, &model.L[l].q_norm_host, &vram_cur, keep_host) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", l);
        if (upload_f32_vec(gptr, &gf, nm, &model.L[l].k_norm_vram, &model.L[l].k_norm_host, &vram_cur, keep_host) != 0) return 1;

        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);      if (upload_mat(gptr, &gf, nm, &model.L[l].wq,    &vram_cur, keep_host) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);      if (upload_mat(gptr, &gf, nm, &model.L[l].wk,    &vram_cur, keep_host) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);      if (upload_mat(gptr, &gf, nm, &model.L[l].wv,    &vram_cur, keep_host) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l); if (upload_mat(gptr, &gf, nm, &model.L[l].wo,    &vram_cur, keep_host) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", l);    if (upload_mat(gptr, &gf, nm, &model.L[l].wgate, &vram_cur, keep_host) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);      if (upload_mat(gptr, &gf, nm, &model.L[l].wup,   &vram_cur, keep_host) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);    if (upload_mat(gptr, &gf, nm, &model.L[l].wdown, &vram_cur, keep_host) != 0) return 1;
    }
    double tu = now_sec() - tu0;
    double vram_gb = gptr ? (double)(vram_cur - (gpu.vram_start + QWEN_WEIGHTS_VRAM_OFF)) / (1024.0 * 1024.0 * 1024.0) : 0.0;
    if (gptr) {
        fprintf(stderr, "Uploaded %.2f GiB of Qwen3-4B weights (SoA Q4_0+Q8_0) to RX 470 GDDR5 in %.2f s (%.1f MB/s incl repack)\n",
                vram_gb, tu, (double)gpu.weight_bytes_per_tok / 1e6 / tu);
    }

    float *logits = (float *)malloc((size_t)gf.vocab_size * sizeof(float));
    ProbIndex *pi = (ProbIndex *)malloc((size_t)gf.vocab_size * sizeof(ProbIndex));
    float verify_max_diff = -1.0f;

    if (do_verify && gptr) {
        CpuState cs; alloc_cpu_state(&cs, &gf); cs.rope_cs = rope_cs;
        // Verify pos=0 AND pos=1 (exercises Q4_0, Q8_0, Q/K RMSNorm, NeoX RoPE, 4:1 GQA, SwiGLU, KV-cache!)
        int test_toks[2] = { 151644, 872 }; // <|im_start|> user
        for (int vp = 0; vp < 2; vp++) {
            float *lg = gpu_forward_qwen(&gf, &model, &gpu, logits, test_toks[vp], vp);
            float *lc = cpu_forward_qwen(&gf, &model, &cs, test_toks[vp], vp);
            float md = 0.0f; int wi = 0;
            for (int i = 0; i < gf.vocab_size; i++) {
                float d = fabsf(lg[i] - lc[i]);
                if (d > md) { md = d; wi = i; }
            }
            if (md > verify_max_diff) verify_max_diff = md;
            int tg = argmax_f(lg, gf.vocab_size), tc = argmax_f(lc, gf.vocab_size);
            fprintf(stderr, "VERIFY Qwen3-4B pos=%d tok=%d: max|GPU-CPU|=%.5f (vocab[%d]: gpu=%.4f cpu=%.4f) top1: gpu=%d cpu=%d -> %s\n",
                    vp, test_toks[vp], md, wi, lg[wi], lc[wi], tg, tc,
                    (md < 5e-2f && tg == tc) ? "EXACT_MATCH_PASS" : "MISMATCH_FAIL");
            if (!(md < 5e-2f && tg == tc)) return 2;
        }
        gpu.submit_seconds = 0; gpu.wait_seconds = 0; gpu.tokens_done = 0;
    }

    if (cpu_bench) {
        CpuState cs; alloc_cpu_state(&cs, &gf); cs.rope_cs = rope_cs;
        // Parse prompt token IDs
        int pids[512]; int np = 0;
        if (prompt_ids_arg) {
            char *cp = strdup(prompt_ids_arg), *toks = strtok(cp, ",");
            while (toks && np < 512) { pids[np++] = atoi(toks); toks = strtok(NULL, ","); }
            free(cp);
        } else {
            int def[] = { 151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271 };
            np = (int)(sizeof(def) / sizeof(def[0]));
            memcpy(pids, def, sizeof(def));
        }
        double t0 = now_sec(), t_gen0 = t0;
        int tok = pids[0], gen = 0;
        char dec[512];
        for (int pos = 0; pos < np + max_tokens && pos < QWEN_MAX_CTX; pos++) {
            float *lg = cpu_forward_qwen(&gf, &model, &cs, tok, pos);
            int next;
            if (pos < np - 1) next = pids[pos + 1];
            else {
                if (pos == np - 1) t_gen0 = now_sec();
                next = argmax_f(lg, gf.vocab_size);
                if (next == gf.eos_token_id) break;
                decode_gpt2_piece(gf.vocab[next], dec, sizeof(dec));
                fputs(dec, stdout); fflush(stdout);
                gen++;
            }
            tok = next;
        }
        double gs = now_sec() - t_gen0;
        printf("\n--- M4 CPU Qwen3-4B (%d tok in %.2f s = %.2f tok/s) ---\n", gen, gs, gen / (gs > 1e-4 ? gs : 1e-4));
        return 0;
    }

    if (serve_mode) {
        printf("{\"type\":\"ready\",\"model\":\"Qwen3-4B-Q4_0.gguf\",\"dim\":%d,\"layers\":%d,\"vocab\":%d,\"seq_len\":%d,"
               "\"vram_mb\":%.1f,\"upload_mb_s\":%.1f,\"verify_max_diff\":%.6g,"
               "\"vram_base\":\"0x%llx\",\"grbm\":\"0x%08x\",\"grbm2\":\"0x%08x\",\"vm_fault\":\"0x%08x\"}\n",
               gf.dim, gf.n_layers, gf.vocab_size, QWEN_MAX_CTX,
               vram_gb * 1024.0, (double)gpu.weight_bytes_per_tok / 1e6 / tu, verify_max_diff,
               (unsigned long long)(gpu.vram_start + QWEN_WEIGHTS_VRAM_OFF),
               gpu_rr(&gpu, GRBM_STATUS), gpu_rr(&gpu, GRBM_STATUS2), gpu_rr(&gpu, VM_CTX0_FAULT_STATUS));
        fflush(stdout);

        char line[32768], dec[512];
        uint64_t total_toks = 0;
        while (fgets(line, sizeof(line), stdin)) {
            if (strncmp(line, "QUIT", 4) == 0) break;
            if (strncmp(line, "PING", 4) == 0) {
                printf("{\"type\":\"status\",\"grbm\":\"0x%08x\",\"grbm2\":\"0x%08x\",\"vm_fault\":\"0x%08x\","
                       "\"total_gemvs\":%llu,\"total_gflops\":%.3f}\n",
                       gpu_rr(&gpu, GRBM_STATUS), gpu_rr(&gpu, GRBM_STATUS2), gpu_rr(&gpu, VM_CTX0_FAULT_STATUS),
                       (unsigned long long)(total_toks * 253ULL), (double)total_toks * 8.0);
                fflush(stdout);
                continue;
            }
            if (strncmp(line, "GEN_IDS ", 8) != 0) continue;
            int mt = 160; float tp = 0.7f, tpp = 0.9f; unsigned long long sd = 0;
            char idstr[24576] = {0};
            if (sscanf(line + 8, "%d %f %f %llu %24575s", &mt, &tp, &tpp, &sd, idstr) < 5) continue;
            int pids[900]; int np = 0;
            char *tk = strtok(idstr, ",");
            while (tk && np < 900) { pids[np++] = atoi(tk); tk = strtok(NULL, ","); }
            if (np < 1) continue;
            uint64_t rng = sd ? (uint64_t)sd : (uint64_t)time(NULL) ^ 0x9e3779b97f4a7c15ULL;

            double ts = now_sec(), tg0 = ts;
            int tok = pids[0], gen = 0, stopped = 0;
            int end_pos = np + mt; if (end_pos > QWEN_MAX_CTX) end_pos = QWEN_MAX_CTX;
            for (int pos = 0; pos < end_pos; pos++) {
                if (check_stop_stdin()) { stopped = 1; break; }
                float *lg = gpu_forward_qwen(&gf, &model, &gpu, logits, tok, pos);
                int next;
                if (pos < np - 1) next = pids[pos + 1];
                else {
                    if (pos == np - 1) {
                        tg0 = now_sec();
                        printf("{\"type\":\"prompt_done\",\"prompt_tokens\":%d,\"prefill_ms\":%.1f}\n",
                               np, (tg0 - ts) * 1000.0);
                        fflush(stdout);
                    }
                    next = sample_tok(lg, gf.vocab_size, tp, tpp, &rng, pi);
                    if (next == gf.eos_token_id) break;
                    gen++; total_toks++;
                    decode_gpt2_piece(gf.vocab[next], dec, sizeof(dec));
                    double dt = now_sec() - tg0; if (dt < 1e-4) dt = 1e-4;
                    printf("{\"type\":\"token\",\"id\":%d,\"text\":", next);
                    print_json_str(stdout, dec);
                    printf(",\"pos\":%d,\"tok_s\":%.2f,\"gemvs\":%llu,\"gflops\":%.3f}\n",
                           pos, gen / dt, (unsigned long long)((pos + 1) * 253), (double)(pos + 1) * 8.0);
                    fflush(stdout);
                }
                tok = next;
            }
            double tot_s = now_sec() - ts, gen_s = now_sec() - tg0; if (gen_s < 1e-4) gen_s = 1e-4;
            printf("{\"type\":\"done\",\"tokens\":%d,\"prompt_tokens\":%d,\"stopped\":%s,"
                   "\"elapsed_s\":%.2f,\"gen_s\":%.2f,\"tok_s\":%.2f,"
                   "\"gemvs\":%llu,\"gflops\":%.3f,\"total_gemvs\":%llu,\"total_gflops\":%.3f,"
                   "\"grbm\":\"0x%08x\",\"grbm2\":\"0x%08x\",\"vm_fault\":\"0x%08x\"}\n",
                   gen, np, stopped ? "true" : "false", tot_s, gen_s, gen / gen_s,
                   (unsigned long long)((np + gen) * 253), (double)(np + gen) * 8.0,
                   (unsigned long long)(total_toks * 253ULL), (double)total_toks * 8.0,
                   gpu_rr(&gpu, GRBM_STATUS), gpu_rr(&gpu, GRBM_STATUS2), gpu_rr(&gpu, VM_CTX0_FAULT_STATUS));
            fflush(stdout);
        }
        return 0;
    }

    // CLI live generation mode on RX 470 8GB!
    int pids[512]; int np = 0;
    if (prompt_ids_arg) {
        char *cp = strdup(prompt_ids_arg), *toks = strtok(cp, ",");
        while (toks && np < 512) { pids[np++] = atoi(toks); toks = strtok(NULL, ","); }
        free(cp);
    } else {
        // Default: <|im_start|>user\nExplain in two sentences why GDDR5 bandwidth matters for LLM inference.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
        int def[] = { 151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271 };
        np = (int)(sizeof(def) / sizeof(def[0]));
        memcpy(pids, def, sizeof(def));
    }

    uint64_t rng = (uint64_t)time(NULL) ^ 0x9e3779b97f4a7c15ULL;
    double ts = now_sec(), tg0 = ts;
    int tok = pids[0], gen = 0;
    char dec[512];
    printf("\n--- RX 470 8GB LIVE QWEN3-4B INFERENCE (%d prompt tok, max %d gen tok) ---\n", np, max_tokens);
    fflush(stdout);
    gpu.submit_seconds = 0; gpu.wait_seconds = 0; gpu.tokens_done = 0;

    for (int pos = 0; pos < np + max_tokens && pos < QWEN_MAX_CTX; pos++) {
        float *lg = gpu_forward_qwen(&gf, &model, &gpu, logits, tok, pos);
        int next;
        if (pos < np - 1) next = pids[pos + 1];
        else {
            if (pos == np - 1) {
                tg0 = now_sec();
                gpu.submit_seconds = 0; gpu.wait_seconds = 0; gpu.tokens_done = 0;
            }
            next = sample_tok(lg, gf.vocab_size, temp, topp, &rng, pi);
            if (next == gf.eos_token_id) break;
            decode_gpt2_piece(gf.vocab[next], dec, sizeof(dec));
            fputs(dec, stdout); fflush(stdout);
            gen++;
        }
        tok = next;
    }
    double gs = now_sec() - tg0; if (gs < 1e-4) gs = 1e-4;
    double eff_bw = ((double)gpu.weight_bytes_per_tok * (double)gen) / gs / 1e9;
    printf("\n--- END (%d tokens in %.2f s = %.2f tok/s | Effective GDDR5 BW: %.1f GB/s | %.2f GiB weights/tok) ---\n",
           gen, gs, gen / gs, eff_bw, (double)gpu.weight_bytes_per_tok / (1024.0 * 1024.0 * 1024.0));
    if (gpu.tokens_done > 0) {
        fprintf(stderr, "PROFILE per token (ms): total=%.2f | submit_mmio=%.3f | gpu_wait=%.2f | cpu_other=%.2f\n",
                1000.0 * gs / gen,
                1000.0 * gpu.submit_seconds / gpu.tokens_done,
                1000.0 * gpu.wait_seconds / gpu.tokens_done,
                1000.0 * (gs - gpu.submit_seconds - gpu.wait_seconds) / gen);
    }
    fprintf(stderr, "POST GRBM_STATUS=0x%08x GRBM_STATUS2=0x%08x VM_FAULT=0x%08x\n",
            gpu_rr(&gpu, GRBM_STATUS), gpu_rr(&gpu, GRBM_STATUS2), gpu_rr(&gpu, VM_CTX0_FAULT_STATUS));
    return 0;
}
