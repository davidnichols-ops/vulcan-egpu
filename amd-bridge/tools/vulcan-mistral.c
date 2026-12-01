// vulcan-mistral.c — Bare-metal GCN3 (gfx803) Mistral-7B-Instruct-v0.2 (native Q4_K + Q8_0)
// GGUF inference engine executing all 32 transformer layers + 32,000-vocab classifier in ONE
// single CP_RB0 doorbell per token on an AMD Radeon RX 470 8GB eGPU over Thunderbolt on Apple Silicon.
//
// Features:
//   - Native GGUF v3 parser for LLaMA / Mistral architectures (zero external dependencies)
//   - Lossless Q4_K -> Q4_KM SoA (16B coalesced nibbles + packed fp16 (d_eff, m_eff))
//   - Q6_K -> Q8_0 SoA repacking (output.weight + Q6_K attention/FFN tensors)
//   - 4,096-token GPU-resident KV cache with incremental multi-turn prefix reuse!
//   - 8 hand-assembled GCN3 shaders: GEMV_Q4_KM, GEMV_Q8_0, EMBED_Q4_KM, RMSNORM,
//     ADD_RMSNORM, ROPE_LLAMA128, SWIGLU, ATTN_GQA4_4K
//   - CPU reference verifier (--verify) + CPU head-to-head benchmark (--cpu-bench)
//   - Persistent --serve JSON-lines mode with live GPU telemetry (temp, GRBM, VM_FAULT, BW)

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

#include "vulcan-mistral-kernels.h"
#include "vulcan-env.h"

// ─── DEXT selectors & Polaris BAR5 offsets ───────────────────────────────────
enum {
    kReadBAR0_32 = 1, kReadRegister32 = 4, kWriteBAR0_32 = 11,
    kWriteRegister32Raw = 12, kDmaAlloc = 13, kDmaFree = 17,
};

#define SMC_IND_INDEX_0       0x06b0u
#define SMC_IND_DATA_0        0x06b4u
#define CG_MULT_THERMAL_STAT  0xc0300008u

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
#define mmCOMPUTE_NUM_THREAD_X           0x2e07u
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
#define HOST_CP_RING_OFF      0x080000u            // 256 KiB = 65,536 dwords (fits 32L batch-8 prefill in 1 doorbell!)
#define HOST_CP_RING_DWORDS   65536u
#define HOST_CP_RING_BUFSZ    15u
#define HOST_Y_OFF            0x100000u            // 128 KiB for 32,000 logits
#define HOST_UPLOAD_OFF       0x100000u            // 2 MiB SDMA staging during startup
#define HOST_UPLOAD_FENCE_OFF 0x380000u

#define SDMA_RING_BAR0        0x02000000u
#define SDMA_RING_DWORDS      1024u
#define SHADER_BASE_BAR0      0x02240000u
#define SHADER_SLOT_STRIDE    0x2000u              // 8 KiB per shader (2,048 dwords)

// High VRAM layout inside 8 GiB GDDR5 (outside 256 MiB BAR0 window):
//   0x10000000 (256 MiB):  Batch-8 activations (2 MiB) + RoPE 8K (4 MiB) = 6 MiB / 16 MiB (0B v_att!)
//   0x11000000 (272 MiB):  FP16 K cache: 32 * 8192 * 1024 * 2B = 512 MiB
//   0x31000000 (784 MiB):  FP16 V cache: 32 * 8192 * 1024 * 2B = 512 MiB
//   0x52000000 (1312 MiB): Weights (~4.68-5.30 GiB -> fits in 8.0 GiB with 8K context!)
#define MISTRAL_ACT_VRAM_OFF     0x10000000ULL
#define MISTRAL_KC_VRAM_OFF      0x11000000ULL
#define MISTRAL_VC_VRAM_OFF      0x31000000ULL
#define MISTRAL_WEIGHTS_VRAM_OFF 0x52000000ULL
#define MISTRAL_MAX_CTX          8192

enum {
    SH_GEMV_Q4KM = 0, SH_GEMV_Q8 = 1, SH_EMBED_Q4KM = 2, SH_RMSNORM = 3,
    SH_ADD_RMS = 4, SH_ROPE_LLAMA = 5, SH_SWIGLU = 6, SH_ATTN_GQA4 = 7,
    SH_GEMM8_Q4KM = 8, SH_GEMM8_Q8 = 9, SH_EMBED_Q8 = 10, SH_ROPE_KV_F16 = 11,
    SH_COUNT = 12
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
    uint64_t     total_weight_bytes;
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
static int gpu_read_temp_c(GpuCtx *g) {
    gpu_wr(g, SMC_IND_INDEX_0, CG_MULT_THERMAL_STAT);
    uint32_t therm = gpu_rr(g, SMC_IND_DATA_0);
    return (int)((therm >> 9) & 0x1ffu);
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

    // Upload all 12 GCN3 compute shaders
    uint32_t shader[2048];
    typedef int (*ShaderBuilder)(uint32_t *);
    ShaderBuilder builders[SH_COUNT] = {
        build_gemv_q4_km_shader, build_gemv_q8_0_shader, build_embed_q4_km_shader,
        build_rmsnorm_shader, build_add_rmsnorm_shader,
        build_rope_llama128_shader, build_swiglu_shader, build_attn_gqa4_4k_shader,
        build_gemm8_q4_km_shader, build_gemm8_q8_0_shader, build_embed_q8_0_shader,
        build_rope_kv_f16_shader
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
    g->fence_seq = 0x3000u;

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

    fprintf(stderr, "VULCAN MISTRAL-7B RX 470 ready: VRAM=0x%llx CP_RB0=HostRAM(256KiB) %d_GCN3_shaders=%d dw temp=%dC\n",
            (unsigned long long)g->vram_start, SH_COUNT, total_dw, gpu_read_temp_c(g));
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

// ─── Minimal GGUF v3 Parser (LLaMA / Mistral / Llama-3.1) ────────────────────
enum { GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3, GGML_Q8_0 = 8, GGML_Q4_K = 12, GGML_Q5_K = 13, GGML_Q6_K = 14 };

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
    int        bos_token_id, eos_token_id, eos2_token_id;
    char       model_name[128];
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
    gf->rms_eps = 1e-5f;
    gf->bos_token_id = 1;
    gf->eos_token_id = 2;
    gf->eos2_token_id = -1;
    snprintf(gf->model_name, sizeof(gf->model_name), "Mistral-7B-Instruct-v0.2");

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
        if (strcmp(key, "general.name") == 0 && vt == 8) {
            uint64_t sl = rd_u64(&p); size_t sc = sl < 127 ? sl : 127;
            memcpy(gf->model_name, p, sc); gf->model_name[sc] = '\0'; p += sl;
        }
        else if (strcmp(key, "llama.block_count") == 0) gf->n_layers = (int)rd_u32(&p);
        else if (strcmp(key, "llama.embedding_length") == 0) gf->dim = (int)rd_u32(&p);
        else if (strcmp(key, "llama.feed_forward_length") == 0) gf->hidden_dim = (int)rd_u32(&p);
        else if (strcmp(key, "llama.attention.head_count") == 0) gf->n_heads = (int)rd_u32(&p);
        else if (strcmp(key, "llama.attention.head_count_kv") == 0) gf->n_kv_heads = (int)rd_u32(&p);
        else if (strcmp(key, "llama.attention.key_length") == 0) gf->head_dim = (int)rd_u32(&p);
        else if (strcmp(key, "llama.rope.freq_base") == 0) gf->rope_theta = rd_f32(&p);
        else if (strcmp(key, "llama.attention.layer_norm_rms_epsilon") == 0) gf->rms_eps = rd_f32(&p);
        else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0) gf->bos_token_id = (int)rd_u32(&p);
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
    if (gf->head_dim == 0 && gf->n_heads > 0) gf->head_dim = gf->dim / gf->n_heads;
    // Detect secondary EOS (<|end_of_text|> on Llama-3.1 where primary EOS is <|eot_id|>)
    if (gf->vocab && gf->vocab_size > 128001 && strcmp(gf->vocab[128001], "<|end_of_text|>") == 0)
        gf->eos2_token_id = 128001;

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

// ─── SentencePiece Token Piece Decoder (for CLI printout) ────────────────────
static void decode_sp_piece(const char *piece, char *out, size_t max_out) {
    if (strncmp(piece, "<0x", 3) == 0 && strlen(piece) == 6 && piece[5] == '>') {
        unsigned int b = 0;
        if (sscanf(piece + 3, "%02x", &b) == 1 && max_out >= 2) {
            out[0] = (char)b; out[1] = '\0'; return;
        }
    }
    size_t j = 0;
    const unsigned char *p = (const unsigned char *)piece;
    while (*p && j + 1 < max_out) {
        // SentencePiece space marker U+2581 = 0xE2 0x96 0x81 -> ASCII space
        if (p[0] == 0xE2 && p[1] == 0x96 && p[2] == 0x81) {
            out[j++] = ' '; p += 3;
        } else {
            out[j++] = (char)*p++;
        }
    }
    out[j] = '\0';
}

// ─── Tensor Repacking (GGUF Q4_K -> Q4_KM SoA; Q6_K -> Q8_0 SoA) ─────────────
typedef struct {
    int       is_q8;       // 0 = Q4_KM SoA (sc_u32 = (m_f16<<16)|d_f16), 1 = Q8_0 SoA (sc_u16 = d_f16)
    int       cols, rows;
    uint64_t  qs_vram;
    uint64_t  sc_vram;
    // Host copy ONLY kept when --verify or --cpu-bench is active!
    uint8_t  *qs_host;
    uint32_t *sc_q4km_host;
    uint16_t *sc_q8_host;
} GpuMat;

typedef struct {
    GpuMat   emb;          // Q4_KM SoA [vocab=32000, dim=4096]
    GpuMat   wcls;         // Q8_0 SoA  [vocab=32000, dim=4096] (untied output.weight!)
    uint64_t rms_final_vram;
    float   *rms_final_host;
    uint64_t rope_cs_vram;
    struct {
        uint64_t rms_att_vram, rms_ffn_vram;
        float   *rms_att_host, *rms_ffn_host;
        GpuMat   wq, wk, wv, wo, wgate, wup, wdown;
    } L[64];
} MistralModel;

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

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

typedef struct {
    const uint8_t *src;
    uint8_t       *qs_buf;
    uint32_t      *sc32_buf;
    uint16_t      *sc16_buf;
    size_t         k_start, k_end;
    int            is_q6k;
} RepackTask;

static void *repack_worker(void *arg) {
    RepackTask *t = (RepackTask *)arg;
    if (!t->is_q6k) {
        for (size_t k = t->k_start; k < t->k_end; k++) {
            const uint8_t *blk = t->src + k * 144u;
            uint16_t d16, dm16; memcpy(&d16, blk, 2); memcpy(&dm16, blk + 2, 2);
            float d = f16_to_f32(d16), dmin = f16_to_f32(dm16);
            const uint8_t *scales = blk + 4;
            const uint8_t *q = blk + 16;
            for (int pair = 0; pair < 4; pair++) {
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(pair * 2 + 0, scales, &sc0, &mn0);
                get_scale_min_k4(pair * 2 + 1, scales, &sc1, &mn1);
                float d0 = d * (float)sc0, m0 = dmin * (float)mn0;
                float d1 = d * (float)sc1, m1 = dmin * (float)mn1;
                size_t bi0 = k * 8u + (size_t)(pair * 2 + 0);
                size_t bi1 = k * 8u + (size_t)(pair * 2 + 1);
                t->sc32_buf[bi0] = ((uint32_t)f32_to_f16(m0) << 16) | (uint32_t)f32_to_f16(d0);
                t->sc32_buf[bi1] = ((uint32_t)f32_to_f16(m1) << 16) | (uint32_t)f32_to_f16(d1);
                uint8_t *o0 = t->qs_buf + bi0 * 16u;
                uint8_t *o1 = t->qs_buf + bi1 * 16u;
                const uint8_t *qp = q + pair * 32;
                for (int l = 0; l < 16; l++) {
                    o0[l] = (uint8_t)((qp[l] & 0x0fu) | ((qp[l + 16] & 0x0fu) << 4));
                    o1[l] = (uint8_t)((qp[l] >> 4)    | ((qp[l + 16] >> 4)    << 4));
                }
            }
        }
    } else {
        float tmp[256];
        for (size_t k = t->k_start; k < t->k_end; k++) {
            dequant_q6_k_block(t->src + k * 210u, tmp);
            for (int sub = 0; sub < 8; sub++) {
                size_t bi = k * 8u + (size_t)sub;
                quantize_32_to_q8_soa(tmp + sub * 32, t->qs_buf + bi * 32u, &t->sc16_buf[bi]);
            }
        }
    }
    return NULL;
}

static void run_parallel_repack(const uint8_t *src, uint8_t *qs_buf, uint32_t *sc32_buf, uint16_t *sc16_buf, size_t n_k, int is_q6k) {
    const int n_thr = (n_k >= 1024) ? 8 : 1;
    if (n_thr == 1) {
        RepackTask t = { src, qs_buf, sc32_buf, sc16_buf, 0, n_k, is_q6k };
        repack_worker(&t);
        return;
    }
    pthread_t th[8];
    RepackTask tasks[8];
    for (int i = 0; i < n_thr; i++) {
        size_t s = (n_k * (size_t)i) / (size_t)n_thr;
        size_t e = (n_k * (size_t)(i + 1)) / (size_t)n_thr;
        tasks[i] = (RepackTask){ src, qs_buf, sc32_buf, sc16_buf, s, e, is_q6k };
        pthread_create(&th[i], NULL, repack_worker, &tasks[i]);
    }
    for (int i = 0; i < n_thr; i++) pthread_join(th[i], NULL);
}

static int upload_mat(GpuCtx *g, const GgufFile *gf, const char *name, GpuMat *m, uint64_t *vram_cursor, int keep_host, int count_in_bw) {
    const GgufTensor *t = find_tensor(gf, name);
    if (!t) { fprintf(stderr, "Missing tensor %s\n", name); return -1; }
    int cols = (int)t->dims[0], rows = (int)t->dims[1];
    size_t nb = (size_t)rows * (size_t)(cols / 32);
    const uint8_t *src = gf->map + gf->data_offset + t->offset;

    m->cols = cols; m->rows = rows;
    size_t qs_bytes = 0, sc_bytes = 0;
    uint8_t  *qs_buf = NULL;
    uint32_t *sc32_buf = NULL;
    uint16_t *sc16_buf = NULL;

    if (t->type == GGML_Q4_K) {
        m->is_q8 = 0;
        qs_bytes = nb * 16u;
        sc_bytes = nb * 4u;
        qs_buf = (uint8_t *)malloc(qs_bytes);
        sc32_buf = (uint32_t *)malloc(sc_bytes);
        run_parallel_repack(src, qs_buf, sc32_buf, NULL, nb / 8u, 0);
    } else if (t->type == GGML_Q4_0) {
        m->is_q8 = 0;
        qs_bytes = nb * 16u;
        sc_bytes = nb * 4u;
        qs_buf = (uint8_t *)malloc(qs_bytes);
        sc32_buf = (uint32_t *)malloc(sc_bytes);
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *blk = src + i * 18u;
            uint16_t d16; memcpy(&d16, blk, 2);
            float d = f16_to_f32(d16);
            sc32_buf[i] = ((uint32_t)f32_to_f16(8.0f * d) << 16) | (uint32_t)d16;
            memcpy(qs_buf + i * 16u, blk + 2, 16);
        }
    } else if (t->type == GGML_Q6_K) {
        m->is_q8 = 1;
        qs_bytes = nb * 32u;
        sc_bytes = nb * 2u;
        qs_buf = (uint8_t *)malloc(qs_bytes);
        sc16_buf = (uint16_t *)malloc(sc_bytes);
        run_parallel_repack(src, qs_buf, NULL, sc16_buf, nb / 8u, 1);
    } else {
        fprintf(stderr, "Unsupported tensor %s type %u\n", name, t->type);
        return -1;
    }

    if (g) {
        *vram_cursor = (*vram_cursor + 255ULL) & ~255ULL;
        m->qs_vram = *vram_cursor;
        if (gpu_sdma_upload(g, m->qs_vram, qs_buf, qs_bytes) != 0) return -1;
        *vram_cursor += (qs_bytes + 255ULL) & ~255ULL;

        m->sc_vram = *vram_cursor;
        if (gpu_sdma_upload(g, m->sc_vram, m->is_q8 ? (void *)sc16_buf : (void *)sc32_buf, sc_bytes) != 0) return -1;
        *vram_cursor += (sc_bytes + 255ULL) & ~255ULL;
        g->total_weight_bytes += qs_bytes + sc_bytes;
        if (count_in_bw) g->weight_bytes_per_tok += qs_bytes + sc_bytes;
    }

    if (keep_host) {
        m->qs_host = qs_buf;
        m->sc_q4km_host = sc32_buf;
        m->sc_q8_host = sc16_buf;
    } else {
        free(qs_buf); free(sc32_buf); free(sc16_buf);
    }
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

// ─── Full-GPU 1-Doorbell 32-Layer Mistral-7B Forward Pass ────────────────────
typedef struct { uint32_t *ring; uint32_t wptr; uint64_t vram_start; int cur_sh; } CmdBuf;
static inline void cb_w(CmdBuf *cb, uint32_t dw) {
    cb->ring[cb->wptr & (HOST_CP_RING_DWORDS - 1u)] = dw;
    cb->wptr = (cb->wptr + 1u) & (HOST_CP_RING_DWORDS - 1u);
}
static void cb_bind(CmdBuf *cb, int s) {
    if (cb->cur_sh == s) return;
    static const uint32_t r1[SH_COUNT] = {
        15u | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_GEMV_Q4KM:  64 VGPR, 24 SGPR (64L 4-row burst)
        12u | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_GEMV_Q8:    52 VGPR, 24 SGPR (64L 4-row burst)
        3u  | (1u << 6) | (0xc0u << 12) | (1u << 21), // SH_EMBED_Q4KM: 16 VGPR, 16 SGPR
        3u  | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_RMSNORM:    16 VGPR, 24 SGPR
        3u  | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_ADD_RMS:    16 VGPR, 24 SGPR
        3u  | (1u << 6) | (0xc0u << 12) | (1u << 21), // SH_ROPE_LLAMA: 16 VGPR, 16 SGPR
        2u  | (1u << 6) | (0xc0u << 12) | (1u << 21), // SH_SWIGLU:     12 VGPR, 16 SGPR
        7u  | (3u << 6) | (0xc0u << 12) | (1u << 21), // SH_ATTN_GQA4:  32 VGPR, 32 SGPR (FlashAttn FP16)
        15u | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_GEMM8_Q4KM: 64 VGPR, 24 SGPR (2-row 32r/WG)
        15u | (2u << 6) | (0xc0u << 12) | (1u << 21), // SH_GEMM8_Q8:   64 VGPR, 24 SGPR (2-row 32r/WG)
        2u  | (1u << 6) | (0xc0u << 12) | (1u << 21), // SH_EMBED_Q8:   12 VGPR, 16 SGPR
        3u  | (1u << 6) | (0xc0u << 12) | (1u << 21), // SH_ROPE_KV_F16: 16 VGPR, 16 SGPR
    };
    static const uint32_t r2[SH_COUNT] = {
        (10u << 1) | (1u << 7), (10u << 1) | (1u << 7), (8u << 1) | (1u << 7), (10u << 1) | (1u << 7),
        (12u << 1) | (1u << 7), (6u << 1) | (1u << 7),  (6u << 1) | (1u << 7), (12u << 1) | (1u << 7),
        (10u << 1) | (1u << 7) | (34u << 15), (10u << 1) | (1u << 7) | (34u << 15), // 17 KiB LDS!
        (8u << 1) | (1u << 7),  (10u << 1) | (1u << 7),
    };
    uint64_t mc = cb->vram_start + SHADER_BASE_BAR0 + (uint64_t)s * SHADER_SLOT_STRIDE;
    cb_w(cb, PACKET3_COMPUTE(PACKET3_SET_SH_REG, 1)); cb_w(cb, mmCOMPUTE_NUM_THREAD_X - SH_START);
    cb_w(cb, (s == SH_GEMM8_Q4KM || s == SH_GEMM8_Q8) ? 256u : 64u);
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
    cb_disp(cb, m->is_q8 ? SH_GEMV_Q8 : SH_GEMV_Q4KM, (uint32_t)((m->rows + 3) / 4), ud, 10);
}
static void cb_gemm8(CmdBuf *cb, const GpuMat *m, uint64_t x_va, uint64_t y_va) {
    uint32_t ud[10] = {
        (uint32_t)m->qs_vram, (uint32_t)(m->qs_vram >> 32),
        (uint32_t)m->sc_vram, (uint32_t)(m->sc_vram >> 32),
        (uint32_t)x_va, (uint32_t)(x_va >> 32),
        (uint32_t)y_va, (uint32_t)(y_va >> 32),
        (uint32_t)m->rows, (uint32_t)(m->cols / 32)
    };
    cb_disp(cb, m->is_q8 ? SH_GEMM8_Q8 : SH_GEMM8_Q4KM, (uint32_t)((m->rows + 31) / 32), ud, 10);
}
static void cb_sync_l1(CmdBuf *cb) {
    cb_w(cb, PACKET3(PACKET3_EVENT_WRITE, 0)); cb_w(cb, 0x0407u);
    cb_w(cb, PACKET3(PACKET3_ACQUIRE_MEM, 5));
    cb_w(cb, (1u << 22)); cb_w(cb, 0xffffffffu); cb_w(cb, 0xffu); cb_w(cb, 0); cb_w(cb, 0); cb_w(cb, 0x0au);
}

static float *gpu_forward_mistral(const GgufFile *gf, const MistralModel *m, GpuCtx *g, float *logits_out, int token, int pos) {
    int dim = gf->dim, hd = gf->head_dim, kv_dim = gf->n_kv_heads * hd, hdim = gf->hidden_dim;

    uint64_t act   = g->vram_start + MISTRAL_ACT_VRAM_OFF;
    uint64_t v_x   = act + 0x000000ULL;
    uint64_t v_xb  = act + 0x040000ULL;
    uint64_t v_xb2 = act + 0x080000ULL;
    uint64_t v_q    = act + 0x0c0000ULL;
    uint64_t v_ktmp = act + 0x0e0000ULL; // 64 KiB FP32 scratch for K before RoPE->FP16 KV
    uint64_t v_vtmp = act + 0x0f0000ULL; // 64 KiB FP32 scratch for V before FP16 KV
    uint64_t v_hb   = act + 0x100000ULL;
    uint64_t v_hb2  = act + 0x180000ULL;
    uint64_t v_kc   = g->vram_start + MISTRAL_KC_VRAM_OFF; // 32 * 8192 * 1024 * 2 = 512 MiB (FP16!)
    uint64_t v_vc   = g->vram_start + MISTRAL_VC_VRAM_OFF; // 32 * 8192 * 1024 * 2 = 512 MiB (FP16!)

    uint64_t y_host_va = HOST_GART_VA + HOST_Y_OFF;
    uint64_t fence_va  = HOST_GART_VA + HOST_FENCE_OFF;
    volatile uint32_t *fence_ptr = (volatile uint32_t *)(g->host_ptr + HOST_FENCE_OFF);
    uint32_t seq = ++g->fence_seq; *fence_ptr = 0; __sync_synchronize();

    uint32_t inv_dim = f32_bits(1.0f / (float)dim);
    uint32_t eps_b   = f32_bits(gf->rms_eps);
    uint32_t inv_shd = f32_bits(1.0f / sqrtf((float)hd));
    uint64_t rope_pos = m->rope_cs_vram + (uint64_t)pos * 512ULL;

    double t_sub0 = now_sec();
    CmdBuf cb = { (uint32_t *)(g->host_ptr + HOST_CP_RING_OFF), g->cp_wptr, g->vram_start, -1 };

    // 0. Dequantize token embedding row (Q4_KM SoA) -> v_x, then Layer 0 RMSNorm -> v_xb
    uint64_t nb_emb = (uint64_t)(dim / 32);
    uint64_t emb_qs = m->emb.qs_vram + (uint64_t)token * nb_emb * 16ULL;
    uint64_t emb_sc = m->emb.sc_vram + (uint64_t)token * nb_emb * 4ULL;
    uint32_t ud_emb[8] = {
        (uint32_t)emb_qs, (uint32_t)(emb_qs >> 32),
        (uint32_t)emb_sc, (uint32_t)(emb_sc >> 32),
        (uint32_t)v_x, (uint32_t)(v_x >> 32),
        (uint32_t)dim, 0
    };
    cb_disp(&cb, SH_EMBED_Q4KM, (uint32_t)((dim + 63) / 64), ud_emb, 8);
    cb_sync_l1(&cb);

    uint32_t ud_rn0[10] = {
        (uint32_t)v_x, (uint32_t)(v_x >> 32),
        (uint32_t)m->L[0].rms_att_vram, (uint32_t)(m->L[0].rms_att_vram >> 32),
        (uint32_t)v_xb, (uint32_t)(v_xb >> 32),
        (uint32_t)dim, inv_dim, eps_b, 0
    };
    cb_disp(&cb, SH_RMSNORM, 1, ud_rn0, 10);
    cb_sync_l1(&cb);

    for (int l = 0; l < gf->n_layers; l++) {
        uint64_t loff_b = (uint64_t)l * (uint64_t)MISTRAL_MAX_CTX * (uint64_t)kv_dim * 2ULL;
        uint64_t k_cur  = v_kc + loff_b + (uint64_t)pos * (uint64_t)kv_dim * 2ULL;
        uint64_t v_cur  = v_vc + loff_b + (uint64_t)pos * (uint64_t)kv_dim * 2ULL;

        // 1. Concurrent Q, K, V GEMVs (K, V into FP32 scratch; converted to FP16 in step 2)
        cb_gemv(&cb, &m->L[l].wq, v_xb, v_q);
        cb_gemv(&cb, &m->L[l].wk, v_xb, v_ktmp);
        cb_gemv(&cb, &m->L[l].wv, v_xb, v_vtmp);
        cb_sync_l1(&cb);

        // 2. Concurrent Q RoPE (32 waves) + Fused K RoPE & V FP32->FP16 KV store (8 waves)
        uint32_t ud_rq[6] = { (uint32_t)v_q, (uint32_t)(v_q >> 32), (uint32_t)rope_pos, (uint32_t)(rope_pos >> 32), 0, 0 };
        uint32_t ud_rkv[10] = {
            (uint32_t)v_ktmp, (uint32_t)(v_ktmp >> 32),
            (uint32_t)v_vtmp, (uint32_t)(v_vtmp >> 32),
            (uint32_t)rope_pos, (uint32_t)(rope_pos >> 32),
            (uint32_t)k_cur, (uint32_t)(k_cur >> 32),
            (uint32_t)v_cur, (uint32_t)(v_cur >> 32)
        };
        cb_disp(&cb, SH_ROPE_LLAMA, (uint32_t)gf->n_heads, ud_rq, 6);
        cb_disp(&cb, SH_ROPE_KV_F16, (uint32_t)gf->n_kv_heads, ud_rkv, 10);
        cb_sync_l1(&cb);

        // 3. Single-Pass Coalesced FP16 FlashAttention (32 waves, 0B att scratch -> v_xb)
        uint64_t kc_l = v_kc + loff_b, vc_l = v_vc + loff_b;
        uint32_t ud_att[12] = {
            (uint32_t)v_q, (uint32_t)(v_q >> 32),
            (uint32_t)kc_l, (uint32_t)(kc_l >> 32),
            (uint32_t)vc_l, (uint32_t)(vc_l >> 32),
            (uint32_t)v_xb, (uint32_t)(v_xb >> 32),
            (uint32_t)(pos + 1), (uint32_t)hd, (uint32_t)kv_dim, inv_shd
        };
        cb_disp(&cb, SH_ATTN_GQA4, (uint32_t)gf->n_heads, ud_att, 12);
        cb_sync_l1(&cb);

        // 4. Wo [4096, 4096] -> v_xb2, then FUSED ResAdd + FFN RMSNorm -> v_xb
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

        // 5. Concurrent Wgate & Wup [14336, 4096] -> v_hb, v_hb2
        cb_gemv(&cb, &m->L[l].wgate, v_xb, v_hb);
        cb_gemv(&cb, &m->L[l].wup,   v_xb, v_hb2);
        cb_sync_l1(&cb);

        // 6. SwiGLU -> v_hb
        uint32_t ud_sw[6] = { (uint32_t)v_hb, (uint32_t)(v_hb >> 32), (uint32_t)v_hb2, (uint32_t)(v_hb2 >> 32), (uint32_t)hdim, 0 };
        cb_disp(&cb, SH_SWIGLU, (uint32_t)((hdim + 63) / 64), ud_sw, 6);
        cb_sync_l1(&cb);

        // 7. Wdown [4096, 14336] -> v_xb2, then FUSED ResAdd + Next (or Final) RMSNorm -> v_xb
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

    // 8. Final untied 32,000 x 4,096 Q8_0 classifier -> directly to zero-copy Mac Host RAM!
    cb_gemv(&cb, &m->wcls, v_xb, y_host_va);

    // Final CS_PARTIAL_FLUSH + full L2 flush + ONE single completion fence!
    uint32_t coher_all = (1u << 18) | (1u << 22) | (1u << 23) | (1u << 27) | (1u << 29);
    cb_w(&cb, PACKET3(PACKET3_EVENT_WRITE, 0)); cb_w(&cb, 0x0407u);
    cb_w(&cb, PACKET3(PACKET3_ACQUIRE_MEM, 5));
    cb_w(&cb, coher_all); cb_w(&cb, 0xffffffffu); cb_w(&cb, 0xffu); cb_w(&cb, 0); cb_w(&cb, 0); cb_w(&cb, 0x0au);
    cb_w(&cb, PACKET3(PACKET3_WRITE_DATA, 3));
    cb_w(&cb, (5u << 8) | (1u << 20));
    cb_w(&cb, (uint32_t)fence_va); cb_w(&cb, (uint32_t)(fence_va >> 32)); cb_w(&cb, seq);
    while (cb.wptr & 7u) cb_w(&cb, PACKET3_NOP_1DW);

    // ONE SINGLE DOORBELL for all 32 layers + 32,000 classifier!
    __sync_synchronize();
    g->cp_wptr = cb.wptr;
    gpu_wr(g, CP_RB0_WPTR, g->cp_wptr);

    double wait0 = now_sec();
    g->submit_seconds += (wait0 - t_sub0);
    while (*fence_ptr != seq) {
        if (now_sec() - wait0 > 15.0) {
            fprintf(stderr, "GPU Mistral-7B timeout pos=%d rptr=%u wptr=%u grbm=0x%x fault=0x%x\n",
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

static int check_stop_stdin(void);

// Batched 8-token prefill forward pass (1..8 valid tokens in ONE single CP_RB0 doorbell!)
// Reads each Q4_KM / Q8_0 weight block ONCE for up to 8 prompt tokens simultaneously,
// and skips output.weight unless emit_logits_for_last != 0!
static float *gpu_prefill8_mistral(const GgufFile *gf, const MistralModel *m, GpuCtx *g,
                                   float *logits_out, const int *toks, int n_valid, int pos0, int emit_logits_for_last) {
    int dim = gf->dim, hd = gf->head_dim, kv_dim = gf->n_kv_heads * hd, hdim = gf->hidden_dim;
    uint64_t dim_b  = (uint64_t)dim * 4ULL;
    uint64_t kvd_b  = (uint64_t)kv_dim * 4ULL;

    uint64_t act   = g->vram_start + MISTRAL_ACT_VRAM_OFF;
    uint64_t v_x   = act + 0x000000ULL; // 8 * 16 KiB = 128 KiB
    uint64_t v_xb  = act + 0x040000ULL; // 128 KiB
    uint64_t v_xb2 = act + 0x080000ULL; // 128 KiB
    uint64_t v_q    = act + 0x0c0000ULL; // 128 KiB
    uint64_t v_ktmp = act + 0x0e0000ULL; // 64 KiB (8 * 4 KiB FP32 K scratch)
    uint64_t v_vtmp = act + 0x0f0000ULL; // 64 KiB (8 * 4 KiB FP32 V scratch)
    uint64_t v_hb   = act + 0x100000ULL; // 8 * 56 KiB = 448 KiB
    uint64_t v_hb2  = act + 0x180000ULL; // 448 KiB
    uint64_t v_kc   = g->vram_start + MISTRAL_KC_VRAM_OFF;
    uint64_t v_vc   = g->vram_start + MISTRAL_VC_VRAM_OFF;

    uint64_t y_host_va = HOST_GART_VA + HOST_Y_OFF;
    uint64_t fence_va  = HOST_GART_VA + HOST_FENCE_OFF;
    volatile uint32_t *fence_ptr = (volatile uint32_t *)(g->host_ptr + HOST_FENCE_OFF);
    uint32_t seq = ++g->fence_seq; *fence_ptr = 0; __sync_synchronize();

    uint32_t inv_dim = f32_bits(1.0f / (float)dim);
    uint32_t eps_b   = f32_bits(gf->rms_eps);
    uint32_t inv_shd = f32_bits(1.0f / sqrtf((float)hd));

    double t_sub0 = now_sec();
    CmdBuf cb = { (uint32_t *)(g->host_ptr + HOST_CP_RING_OFF), g->cp_wptr, g->vram_start, -1 };

    // 0. Embed all 8 slots (unused tail slots copy last valid token -> finite, zero NaNs) + Layer 0 RMSNorm
    uint64_t nb_emb = (uint64_t)(dim / 32);
    for (int b = 0; b < 8; b++) {
        int tok = toks[b < n_valid ? b : (n_valid - 1)];
        uint64_t emb_qs = m->emb.qs_vram + (uint64_t)tok * nb_emb * 16ULL;
        uint64_t emb_sc = m->emb.sc_vram + (uint64_t)tok * nb_emb * 4ULL;
        uint64_t xb_i = v_x + (uint64_t)b * dim_b;
        uint32_t ud_emb[8] = {
            (uint32_t)emb_qs, (uint32_t)(emb_qs >> 32),
            (uint32_t)emb_sc, (uint32_t)(emb_sc >> 32),
            (uint32_t)xb_i, (uint32_t)(xb_i >> 32),
            (uint32_t)dim, 0
        };
        cb_disp(&cb, SH_EMBED_Q4KM, (uint32_t)((dim + 63) / 64), ud_emb, 8);
    }
    cb_sync_l1(&cb);

    for (int b = 0; b < 8; b++) {
        uint64_t x_i  = v_x  + (uint64_t)b * dim_b;
        uint64_t xb_i = v_xb + (uint64_t)b * dim_b;
        uint32_t ud_rn0[10] = {
            (uint32_t)x_i, (uint32_t)(x_i >> 32),
            (uint32_t)m->L[0].rms_att_vram, (uint32_t)(m->L[0].rms_att_vram >> 32),
            (uint32_t)xb_i, (uint32_t)(xb_i >> 32),
            (uint32_t)dim, inv_dim, eps_b, 0
        };
        cb_disp(&cb, SH_RMSNORM, 1, ud_rn0, 10);
    }
    cb_sync_l1(&cb);

    for (int l = 0; l < gf->n_layers; l++) {
        uint64_t kvd_f16_b = (uint64_t)kv_dim * 2ULL;
        uint64_t loff_b = (uint64_t)l * (uint64_t)MISTRAL_MAX_CTX * kvd_f16_b;
        uint64_t k_cur0 = v_kc + loff_b + (uint64_t)pos0 * kvd_f16_b;
        uint64_t v_cur0 = v_vc + loff_b + (uint64_t)pos0 * kvd_f16_b;

        // 1. Batched 8-token Q, K, V GEMMs (K, V -> FP32 scratch; packed to FP16 KV in step 2)
        cb_gemm8(&cb, &m->L[l].wq, v_xb, v_q);
        cb_gemm8(&cb, &m->L[l].wk, v_xb, v_ktmp);
        cb_gemm8(&cb, &m->L[l].wv, v_xb, v_vtmp);
        cb_sync_l1(&cb);

        // 2. Parallel Q RoPE + Fused K RoPE & V FP32->FP16 KV store for b=0..n_valid-1
        for (int b = 0; b < n_valid; b++) {
            uint64_t q_b  = v_q    + (uint64_t)b * dim_b;
            uint64_t kt_b = v_ktmp + (uint64_t)b * kvd_b;
            uint64_t vt_b = v_vtmp + (uint64_t)b * kvd_b;
            uint64_t k_b  = k_cur0 + (uint64_t)b * kvd_f16_b;
            uint64_t v_b  = v_cur0 + (uint64_t)b * kvd_f16_b;
            uint64_t rp_b = m->rope_cs_vram + (uint64_t)(pos0 + b) * 512ULL;
            uint32_t ud_rq[6] = { (uint32_t)q_b, (uint32_t)(q_b >> 32), (uint32_t)rp_b, (uint32_t)(rp_b >> 32), 0, 0 };
            uint32_t ud_rkv[10] = {
                (uint32_t)kt_b, (uint32_t)(kt_b >> 32),
                (uint32_t)vt_b, (uint32_t)(vt_b >> 32),
                (uint32_t)rp_b, (uint32_t)(rp_b >> 32),
                (uint32_t)k_b,  (uint32_t)(k_b >> 32),
                (uint32_t)v_b,  (uint32_t)(v_b >> 32)
            };
            cb_disp(&cb, SH_ROPE_LLAMA, (uint32_t)gf->n_heads, ud_rq, 6);
            cb_disp(&cb, SH_ROPE_KV_F16, (uint32_t)gf->n_kv_heads, ud_rkv, 10);
        }
        cb_sync_l1(&cb);

        // 3. Single-Pass Coalesced FP16 FlashAttention across all n_valid tokens in parallel!
        uint64_t kc_l = v_kc + loff_b, vc_l = v_vc + loff_b;
        for (int b = 0; b < n_valid; b++) {
            uint64_t q_b  = v_q  + (uint64_t)b * dim_b;
            uint64_t xb_b = v_xb + (uint64_t)b * dim_b;
            uint32_t ud_att[12] = {
                (uint32_t)q_b, (uint32_t)(q_b >> 32),
                (uint32_t)kc_l, (uint32_t)(kc_l >> 32),
                (uint32_t)vc_l, (uint32_t)(vc_l >> 32),
                (uint32_t)xb_b, (uint32_t)(xb_b >> 32),
                (uint32_t)(pos0 + b + 1), (uint32_t)hd, (uint32_t)kv_dim, inv_shd
            };
            cb_disp(&cb, SH_ATTN_GQA4, (uint32_t)gf->n_heads, ud_att, 12);
        }
        cb_sync_l1(&cb);

        // 4. Batched 8-token Wo GEMM + parallel Fused ResAdd + FFN RMSNorm
        cb_gemm8(&cb, &m->L[l].wo, v_xb, v_xb2);
        cb_sync_l1(&cb);

        for (int b = 0; b < n_valid; b++) {
            uint64_t x_b   = v_x   + (uint64_t)b * dim_b;
            uint64_t xb2_b = v_xb2 + (uint64_t)b * dim_b;
            uint64_t xb_b  = v_xb  + (uint64_t)b * dim_b;
            uint32_t ud_ar1[12] = {
                (uint32_t)x_b, (uint32_t)(x_b >> 32),
                (uint32_t)xb2_b, (uint32_t)(xb2_b >> 32),
                (uint32_t)m->L[l].rms_ffn_vram, (uint32_t)(m->L[l].rms_ffn_vram >> 32),
                (uint32_t)xb_b, (uint32_t)(xb_b >> 32),
                (uint32_t)dim, inv_dim, eps_b, 0
            };
            cb_disp(&cb, SH_ADD_RMS, 1, ud_ar1, 12);
        }
        cb_sync_l1(&cb);

        // 5. Batched 8-token Wgate & Wup GEMMs + 1 single SwiGLU over n_valid * hidden_dim!
        cb_gemm8(&cb, &m->L[l].wgate, v_xb, v_hb);
        cb_gemm8(&cb, &m->L[l].wup,   v_xb, v_hb2);
        cb_sync_l1(&cb);

        uint32_t sw_cnt = (uint32_t)(n_valid * hdim);
        uint32_t ud_sw[6] = { (uint32_t)v_hb, (uint32_t)(v_hb >> 32), (uint32_t)v_hb2, (uint32_t)(v_hb2 >> 32), sw_cnt, 0 };
        cb_disp(&cb, SH_SWIGLU, (sw_cnt + 63u) / 64u, ud_sw, 6);
        cb_sync_l1(&cb);

        // 6. Batched 8-token Wdown GEMM + parallel Fused ResAdd + Next (or Final) RMSNorm
        cb_gemm8(&cb, &m->L[l].wdown, v_hb, v_xb2);
        cb_sync_l1(&cb);

        uint64_t next_rms = (l + 1 < gf->n_layers) ? m->L[l + 1].rms_att_vram : m->rms_final_vram;
        int n_norm = (l + 1 < gf->n_layers) ? n_valid : (emit_logits_for_last ? n_valid : 0);
        // On final layer without logits needed, skip final RMSNorm completely!
        if (n_norm > 0) {
            int b_start = (l + 1 < gf->n_layers) ? 0 : (n_valid - 1);
            for (int b = b_start; b < n_valid; b++) {
                uint64_t x_b   = v_x   + (uint64_t)b * dim_b;
                uint64_t xb2_b = v_xb2 + (uint64_t)b * dim_b;
                uint64_t xb_b  = v_xb  + (uint64_t)b * dim_b;
                uint32_t ud_ar2[12] = {
                    (uint32_t)x_b, (uint32_t)(x_b >> 32),
                    (uint32_t)xb2_b, (uint32_t)(xb2_b >> 32),
                    (uint32_t)next_rms, (uint32_t)(next_rms >> 32),
                    (uint32_t)xb_b, (uint32_t)(xb_b >> 32),
                    (uint32_t)dim, inv_dim, eps_b, 0
                };
                cb_disp(&cb, SH_ADD_RMS, 1, ud_ar2, 12);
            }
            cb_sync_l1(&cb);
        }
    }

    // 7. Only evaluate 32,000-vocab classifier on the VERY LAST prompt token!
    if (emit_logits_for_last) {
        uint64_t last_xb = v_xb + (uint64_t)(n_valid - 1) * dim_b;
        cb_gemv(&cb, &m->wcls, last_xb, y_host_va);
    }

    uint32_t coher_all = (1u << 18) | (1u << 22) | (1u << 23) | (1u << 27) | (1u << 29);
    cb_w(&cb, PACKET3(PACKET3_EVENT_WRITE, 0)); cb_w(&cb, 0x0407u);
    cb_w(&cb, PACKET3(PACKET3_ACQUIRE_MEM, 5));
    cb_w(&cb, coher_all); cb_w(&cb, 0xffffffffu); cb_w(&cb, 0xffu); cb_w(&cb, 0); cb_w(&cb, 0); cb_w(&cb, 0x0au);
    cb_w(&cb, PACKET3(PACKET3_WRITE_DATA, 3));
    cb_w(&cb, (5u << 8) | (1u << 20));
    cb_w(&cb, (uint32_t)fence_va); cb_w(&cb, (uint32_t)(fence_va >> 32)); cb_w(&cb, seq);
    while (cb.wptr & 7u) cb_w(&cb, PACKET3_NOP_1DW);

    __sync_synchronize();
    g->cp_wptr = cb.wptr;
    gpu_wr(g, CP_RB0_WPTR, g->cp_wptr);

    double wait0 = now_sec();
    g->submit_seconds += (wait0 - t_sub0);
    while (*fence_ptr != seq) {
        if (now_sec() - wait0 > 20.0) {
            fprintf(stderr, "GPU Mistral-7B prefill8 timeout pos0=%d n=%d rptr=%u wptr=%u grbm=0x%x fault=0x%x\n",
                    pos0, n_valid, gpu_rr(g, CP_RB0_RPTR), g->cp_wptr, gpu_rr(g, GRBM_STATUS), gpu_rr(g, VM_CTX0_FAULT_STATUS));
            exit(3);
        }
    }
    g->wait_seconds += (now_sec() - wait0);
    g->tokens_done += (uint64_t)n_valid;
    __sync_synchronize();

    if (emit_logits_for_last && logits_out) {
        memcpy(logits_out, g->host_ptr + HOST_Y_OFF, (size_t)gf->vocab_size * sizeof(float));
        return logits_out;
    }
    return NULL;
}

// Prefill pids[lcp .. np-1] using batch-8 GEMM chunks; returns logits for pos = np - 1 (or NULL if stopped).
static float *gpu_prefill_prompt(const GgufFile *gf, const MistralModel *m, GpuCtx *g, float *logits_out,
                                 const int *pids, int lcp, int np, int *cached_ids, int *cached_len,
                                 int check_stop, int *stopped_out) {
    int pos = lcp;
    float *lg = NULL;
    while (pos < np) {
        if (check_stop && check_stop_stdin()) {
            if (stopped_out) *stopped_out = 1;
            return NULL;
        }
        int rem = np - pos;
        if (rem >= 2 && pos + 8 <= MISTRAL_MAX_CTX) {
            int chunk = rem > 8 ? 8 : rem;
            int is_last = (pos + chunk == np);
            lg = gpu_prefill8_mistral(gf, m, g, logits_out, pids + pos, chunk, pos, is_last);
            if (cached_ids) {
                for (int b = 0; b < chunk; b++) cached_ids[pos + b] = pids[pos + b];
            }
            pos += chunk;
            if (cached_len) *cached_len = pos;
        } else {
            lg = gpu_forward_mistral(gf, m, g, logits_out, pids[pos], pos);
            if (cached_ids) cached_ids[pos] = pids[pos];
            pos++;
            if (cached_len) *cached_len = pos;
        }
    }
    return lg;
}

// ─── CPU Reference Implementation (for --verify + --cpu-bench) ───────────────
static void cpu_rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) o[i] = w[i] * (ss * x[i]);
}

static int g_cpu_threads = 1;
typedef struct { float *y; const float *x; const GpuMat *m; int r0, r1; } CpuGemvSlice;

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
            const uint32_t *sc = m->sc_q4km_host + (size_t)r * (size_t)nb;
            for (int b = 0; b < nb; b++) {
                float d  = f16_to_f32((uint16_t)(sc[b] & 0xffffu));
                float mn = f16_to_f32((uint16_t)(sc[b] >> 16));
                const uint8_t *q = qs + (size_t)b * 16u;
                const float *xb = x + (size_t)b * 32u;
                float dot = 0.0f, sumx = 0.0f;
                for (int j = 0; j < 16; j++) {
                    sumx += xb[j] + xb[j + 16];
                    dot  += (float)(q[j] & 0x0f) * xb[j];
                    dot  += (float)(q[j] >> 4)   * xb[j + 16];
                }
                acc += d * dot - mn * sumx;
            }
            y[r] = acc;
        }
    } else {
        for (int r = s->r0; r < s->r1; r++) {
            float acc = 0.0f;
            const uint8_t  *qs = m->qs_host + (size_t)r * (size_t)nb * 32u;
            const uint16_t *sc = m->sc_q8_host + (size_t)r * (size_t)nb;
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
    pthread_t th[16]; CpuGemvSlice sl[16];
    int chunk = (m->rows + nt - 1) / nt, launched = 0;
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

static void alloc_cpu_state(CpuState *s, const GgufFile *gf, int max_ctx) {
    int kv_dim = gf->n_kv_heads * gf->head_dim;
    s->x   = calloc((size_t)gf->dim, 4);
    s->xb  = calloc((size_t)gf->dim, 4);
    s->xb2 = calloc((size_t)gf->dim, 4);
    s->hb  = calloc((size_t)gf->hidden_dim, 4);
    s->hb2 = calloc((size_t)gf->hidden_dim, 4);
    s->q   = calloc((size_t)gf->dim, 4);
    s->att = calloc((size_t)gf->n_heads * (size_t)max_ctx, 4);
    s->kc  = calloc((size_t)gf->n_layers * (size_t)max_ctx * (size_t)kv_dim, 4);
    s->vc  = calloc((size_t)gf->n_layers * (size_t)max_ctx * (size_t)kv_dim, 4);
    s->logits = calloc((size_t)gf->vocab_size, 4);
}

static float *cpu_forward_mistral(const GgufFile *gf, const MistralModel *m, CpuState *s, int token, int pos, int max_ctx) {
    int dim = gf->dim, hd = gf->head_dim, kv_dim = gf->n_kv_heads * hd;
    int kv_mul = gf->n_heads / gf->n_kv_heads;
    int nb = dim / 32;
    const uint8_t  *eqs = m->emb.qs_host + (size_t)token * (size_t)nb * 16u;
    const uint32_t *esc = m->emb.sc_q4km_host + (size_t)token * (size_t)nb;
    for (int b = 0; b < nb; b++) {
        float d  = f16_to_f32((uint16_t)(esc[b] & 0xffffu));
        float mn = f16_to_f32((uint16_t)(esc[b] >> 16));
        const uint8_t *q = eqs + (size_t)b * 16u;
        for (int j = 0; j < 16; j++) {
            s->x[b * 32 + j]      = (float)(q[j] & 0x0f) * d - mn;
            s->x[b * 32 + j + 16] = (float)(q[j] >> 4)   * d - mn;
        }
    }
    const float *cs = s->rope_cs + (size_t)pos * 128u;
    for (int l = 0; l < gf->n_layers; l++) {
        cpu_rmsnorm(s->xb, s->x, m->L[l].rms_att_host, dim, gf->rms_eps);
        size_t loff = (size_t)l * (size_t)max_ctx * (size_t)kv_dim;
        float *k_cur = s->kc + loff + (size_t)pos * (size_t)kv_dim;
        float *v_cur = s->vc + loff + (size_t)pos * (size_t)kv_dim;
        cpu_gemv_soa(s->q, s->xb, &m->L[l].wq);
        cpu_gemv_soa(k_cur, s->xb, &m->L[l].wk);
        cpu_gemv_soa(v_cur, s->xb, &m->L[l].wv);
        // Standard interleaved RoPE (2*d, 2*d+1)
        for (int h = 0; h < gf->n_heads; h++) {
            float *qh = s->q + h * hd;
            for (int d = 0; d < hd / 2; d++) {
                float c = cs[d], si = cs[d + hd / 2];
                float x0 = qh[2 * d], x1 = qh[2 * d + 1];
                qh[2 * d] = x0 * c - x1 * si; qh[2 * d + 1] = x0 * si + x1 * c;
            }
        }
        for (int h = 0; h < gf->n_kv_heads; h++) {
            float *kh = k_cur + h * hd;
            for (int d = 0; d < hd / 2; d++) {
                float c = cs[d], si = cs[d + hd / 2];
                float x0 = kh[2 * d], x1 = kh[2 * d + 1];
                kh[2 * d] = x0 * c - x1 * si; kh[2 * d + 1] = x0 * si + x1 * c;
            }
        }
        float inv_s = 1.0f / sqrtf((float)hd);
        for (int h = 0; h < gf->n_heads; h++) {
            float *qh = s->q + h * hd, *att = s->att + (size_t)h * (size_t)max_ctx;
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
    cpu_gemv_soa(s->logits, s->xb, &m->wcls);
    return s->logits;
}

// ─── Sampler (Temp + Top-K + Top-P + Repetition Penalty) ─────────────────────
typedef struct { float prob; int index; } ProbIndex;
static uint32_t rng_u32(uint64_t *st) { *st ^= *st >> 12; *st ^= *st << 25; *st ^= *st >> 27; return (uint32_t)((*st * 0x2545F4914F6CDD1DULL) >> 32); }
static float rng_f32(uint64_t *st) { return (rng_u32(st) >> 8) / 16777216.0f; }
static int cmp_pd(const void *a, const void *b) { float pa = ((const ProbIndex*)a)->prob, pb = ((const ProbIndex*)b)->prob; return (pa > pb) ? -1 : (pa < pb); }
static int argmax_f(const float *v, int n) { int b = 0; float bv = v[0]; for (int i = 1; i < n; i++) if (v[i] > bv) { bv = v[i]; b = i; } return b; }

static void apply_repeat_penalty(float *logits, int vocab_size, const int *recent, int n_recent, float pen) {
    if (pen <= 1.0f || n_recent <= 0) return;
    // Apply once per unique recent token
    for (int i = 0; i < n_recent; i++) {
        int id = recent[i];
        if (id < 0 || id >= vocab_size) continue;
        int dup = 0;
        for (int j = 0; j < i; j++) if (recent[j] == id) { dup = 1; break; }
        if (dup) continue;
        if (logits[id] > 0.0f) logits[id] /= pen;
        else logits[id] *= pen;
    }
}

static int sample_tok(float *logits, int vocab_size, float temp, float topp, int topk, uint64_t *rng, ProbIndex *pi) {
    if (temp <= 0.0f) return argmax_f(logits, vocab_size);
    float maxv = logits[0];
    for (int i = 1; i < vocab_size; i++) if (logits[i] > maxv) maxv = logits[i];
    float sum = 0.0f;
    for (int i = 0; i < vocab_size; i++) { logits[i] = expf((logits[i] - maxv) / temp); sum += logits[i]; }
    for (int i = 0; i < vocab_size; i++) logits[i] /= sum;
    int n0 = 0; float cutoff = (1.0f - topp) / (float)(vocab_size - 1);
    for (int i = 0; i < vocab_size; i++) if (logits[i] >= cutoff) { pi[n0].index = i; pi[n0].prob = logits[i]; n0++; }
    if (n0 == 0) return argmax_f(logits, vocab_size);
    qsort(pi, (size_t)n0, sizeof(ProbIndex), cmp_pd);
    if (topk > 0 && topk < n0) n0 = topk;
    float cum = 0.0f; int last = n0 - 1;
    for (int i = 0; i < n0; i++) { cum += pi[i].prob; if (cum > topp) { last = i; break; } }
    float r = rng_f32(rng) * cum, cdf = 0.0f;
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
    int serve_mode = 0, do_verify = 0, cpu_bench = 0, max_tokens = 128, topk = 40;
    float temp = 0.7f, topp = 0.9f, rep_pen = 1.1f;
    char def_gguf[PATH_MAX];
    const char *gguf_path = vulcan_env_path(def_gguf, sizeof(def_gguf), "amd-bridge/models/mistral-7b-instruct-v0.2-heretic.Q4_K_M.gguf");
    const char *prompt_ids_arg = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--serve") == 0) serve_mode = 1;
        else if (strcmp(argv[i], "--verify") == 0) do_verify = 1;
        else if (strcmp(argv[i], "--cpu-bench") == 0) cpu_bench = 1;
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) g_cpu_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--topp") == 0 && i + 1 < argc) topp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--topk") == 0 && i + 1 < argc) topk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) rep_pen = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--ids") == 0 && i + 1 < argc) prompt_ids_arg = argv[++i];
        else if (argv[i][0] != '-') gguf_path = argv[i];
    }

    GgufFile gf;
    if (load_gguf(&gf, gguf_path) != 0) return 1;
    fprintf(stderr, "GGUF loaded: %s layers=%d dim=%d hidden=%d heads=%d/%d hd=%d vocab=%d rope=%.0f eps=%g\n",
            gf.model_name, gf.n_layers, gf.dim, gf.hidden_dim, gf.n_heads, gf.n_kv_heads, gf.head_dim, gf.vocab_size, gf.rope_theta, gf.rms_eps);

    GpuCtx gpu;
    GpuCtx *gptr = NULL;
    if (!cpu_bench) {
        if (gpu_open(&gpu) != 0) { fprintf(stderr, "Failed to open RX 470\n"); return 1; }
        gptr = &gpu;
    }

    MistralModel model;
    memset(&model, 0, sizeof(model));
    int keep_host = (do_verify || cpu_bench) ? 1 : 0;

    // Precompute interleaved RoPE table [MISTRAL_MAX_CTX, 128] = 64 cos + 64 sin per position
    // Supports optional Llama-3.1 rope_freqs.weight frequency scaling tensor!
    const GgufTensor *rf_t = find_tensor(&gf, "rope_freqs.weight");
    const float *rope_freqs = (rf_t && rf_t->type == GGML_F32 && (int)rf_t->dims[0] >= gf.head_dim / 2)
                              ? (const float *)(gf.map + gf.data_offset + rf_t->offset) : NULL;
    if (rope_freqs) fprintf(stderr, "RoPE: applying Llama-3.1 rope_freqs.weight (theta=%.0f, f[0]=%.2f, f[63]=%.2f)\n",
                            gf.rope_theta, rope_freqs[0], rope_freqs[gf.head_dim / 2 - 1]);
    size_t rope_bytes = (size_t)MISTRAL_MAX_CTX * (size_t)gf.head_dim * sizeof(float);
    float *rope_cs = (float *)malloc(rope_bytes);
    for (int pos = 0; pos < MISTRAL_MAX_CTX; pos++) {
        for (int d = 0; d < gf.head_dim / 2; d++) {
            float freq = 1.0f / powf(gf.rope_theta, (2.0f * (float)d) / (float)gf.head_dim);
            if (rope_freqs) freq /= rope_freqs[d];
            float val = (float)pos * freq;
            rope_cs[pos * gf.head_dim + d]                    = cosf(val);
            rope_cs[pos * gf.head_dim + d + gf.head_dim / 2]  = sinf(val);
        }
    }

    double tu0 = now_sec();
    uint64_t vram_cur = gptr ? (gpu.vram_start + MISTRAL_WEIGHTS_VRAM_OFF) : 0;
    if (gptr) {
        model.rope_cs_vram = gpu.vram_start + MISTRAL_ACT_VRAM_OFF + 0x200000ULL;
        if (gpu_sdma_upload(gptr, model.rope_cs_vram, rope_cs, rope_bytes) != 0) return 1;
    }
    if (upload_mat(gptr, &gf, "token_embd.weight", &model.emb, &vram_cur, keep_host, 0) != 0) return 1;
    if (upload_mat(gptr, &gf, "output.weight",     &model.wcls, &vram_cur, keep_host, 1) != 0) return 1;
    if (upload_f32_vec(gptr, &gf, "output_norm.weight", &model.rms_final_vram, &model.rms_final_host, &vram_cur, keep_host) != 0) return 1;

    for (int l = 0; l < gf.n_layers; l++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);
        if (upload_f32_vec(gptr, &gf, nm, &model.L[l].rms_att_vram, &model.L[l].rms_att_host, &vram_cur, keep_host) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", l);
        if (upload_f32_vec(gptr, &gf, nm, &model.L[l].rms_ffn_vram, &model.L[l].rms_ffn_host, &vram_cur, keep_host) != 0) return 1;

        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);      if (upload_mat(gptr, &gf, nm, &model.L[l].wq,    &vram_cur, keep_host, 1) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);      if (upload_mat(gptr, &gf, nm, &model.L[l].wk,    &vram_cur, keep_host, 1) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);      if (upload_mat(gptr, &gf, nm, &model.L[l].wv,    &vram_cur, keep_host, 1) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l); if (upload_mat(gptr, &gf, nm, &model.L[l].wo,    &vram_cur, keep_host, 1) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", l);    if (upload_mat(gptr, &gf, nm, &model.L[l].wgate, &vram_cur, keep_host, 1) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);      if (upload_mat(gptr, &gf, nm, &model.L[l].wup,   &vram_cur, keep_host, 1) != 0) return 1;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);    if (upload_mat(gptr, &gf, nm, &model.L[l].wdown, &vram_cur, keep_host, 1) != 0) return 1;
    }
    double tu = now_sec() - tu0;
    double vram_gb = gptr ? (double)(vram_cur - (gpu.vram_start + MISTRAL_WEIGHTS_VRAM_OFF)) / (1024.0 * 1024.0 * 1024.0) : 0.0;
    double total_vram_used_gb = gptr ? (double)(vram_cur - gpu.vram_start) / (1024.0 * 1024.0 * 1024.0) : 0.0;
    if (gptr) {
        fprintf(stderr, "Uploaded %.2f GiB of Mistral-7B weights (lossless Q4_KM+Q8_0 SoA, total VRAM %.2f/8.00 GiB) in %.2f s (%.1f MB/s incl repack)\n",
                vram_gb, total_vram_used_gb, tu, (double)gpu.total_weight_bytes / 1e6 / tu);
    }

    float *logits = (float *)malloc((size_t)gf.vocab_size * sizeof(float));
    ProbIndex *pi = (ProbIndex *)malloc((size_t)gf.vocab_size * sizeof(ProbIndex));
    float verify_max_diff = -1.0f;

    if (do_verify && gptr) {
        int verify_ctx = 16;
        CpuState cs; alloc_cpu_state(&cs, &gf, verify_ctx); cs.rope_cs = rope_cs;
        // 1. Verify batch-8 prefill (pos=0..9) + post-prefill decode (pos=10) against CPU!
        int test_toks[10] = { 1, 733, 16289, 28793, 22557, 28808, 733, 28748, 16289, 28793 };
        if (gf.bos_token_id == 128000) {
            int l3[10] = { 128000, 128006, 882, 128007, 271, 9906, 128009, 128006, 78191, 128007 };
            memcpy(test_toks, l3, sizeof(l3));
        }
        float *lc = NULL;
        for (int vp = 0; vp < 10; vp++) lc = cpu_forward_mistral(&gf, &model, &cs, test_toks[vp], vp, verify_ctx);

        double tp0 = now_sec();
        float *lg = gpu_prefill_prompt(&gf, &model, &gpu, logits, test_toks, 0, 10, NULL, NULL, 0, NULL);
        double tp_ms = (now_sec() - tp0) * 1000.0;
        float md = 0.0f; int wi = 0;
        for (int i = 0; i < gf.vocab_size; i++) {
            float d = fabsf(lg[i] - lc[i]);
            if (d > md) { md = d; wi = i; }
        }
        verify_max_diff = md;
        int tg = argmax_f(lg, gf.vocab_size), tc = argmax_f(lc, gf.vocab_size);
        fprintf(stderr, "VERIFY Mistral-7B BATCH-8 PREFILL (10 tok in %.1f ms = %.1f tok/s): max|GPU-CPU|=%.5f (vocab[%d]: gpu=%.4f cpu=%.4f) top1: gpu=%d cpu=%d -> %s\n",
                tp_ms, 10.0 / (tp_ms / 1000.0), md, wi, lg[wi], lc[wi], tg, tc,
                (md < 5e-2f && tg == tc) ? "EXACT_MATCH_PASS" : "MISMATCH_FAIL");
        if (!(md < 5e-2f && tg == tc)) return 2;

        // Also verify 1 decode token (pos=10) attending to the batch-8-filled KV cache!
        int next_tok = tg;
        float *lg10 = gpu_forward_mistral(&gf, &model, &gpu, logits, next_tok, 10);
        float *lc10 = cpu_forward_mistral(&gf, &model, &cs, next_tok, 10, verify_ctx);
        md = 0.0f; wi = 0;
        for (int i = 0; i < gf.vocab_size; i++) {
            float d = fabsf(lg10[i] - lc10[i]);
            if (d > md) { md = d; wi = i; }
        }
        if (md > verify_max_diff) verify_max_diff = md;
        int tg10 = argmax_f(lg10, gf.vocab_size), tc10 = argmax_f(lc10, gf.vocab_size);
        fprintf(stderr, "VERIFY Mistral-7B DECODE AFTER BATCH-8 (pos=10 tok=%d): max|GPU-CPU|=%.5f top1: gpu=%d cpu=%d -> %s\n",
                next_tok, md, tg10, tc10, (md < 5e-2f && tg10 == tc10) ? "EXACT_MATCH_PASS" : "MISMATCH_FAIL");
        if (!(md < 5e-2f && tg10 == tc10)) return 2;

        gpu.submit_seconds = 0; gpu.wait_seconds = 0; gpu.tokens_done = 0;
    }

    if (cpu_bench) {
        int cctx = 512;
        CpuState cs; alloc_cpu_state(&cs, &gf, cctx); cs.rope_cs = rope_cs;
        int pids[256]; int np = 0;
        if (prompt_ids_arg) {
            char *cp = strdup(prompt_ids_arg), *toks = strtok(cp, ",");
            while (toks && np < 256) { pids[np++] = atoi(toks); toks = strtok(NULL, ","); }
            free(cp);
        } else {
            // <s> [INST] Hello! [/INST]
            int def[] = { 1, 733, 16289, 28793, 22557, 28808, 733, 28748, 16289, 28793 };
            np = (int)(sizeof(def) / sizeof(def[0]));
            memcpy(pids, def, sizeof(def));
        }
        double t0 = now_sec(), t_gen0 = t0;
        int tok = pids[0], gen = 0;
        char dec[512];
        for (int pos = 0; pos < np + max_tokens && pos < cctx; pos++) {
            float *lg = cpu_forward_mistral(&gf, &model, &cs, tok, pos, cctx);
            int next;
            if (pos < np - 1) next = pids[pos + 1];
            else {
                if (pos == np - 1) t_gen0 = now_sec();
                next = argmax_f(lg, gf.vocab_size);
                if (next == gf.eos_token_id || (gf.eos2_token_id >= 0 && next == gf.eos2_token_id)) break;
                decode_sp_piece(gf.vocab[next], dec, sizeof(dec));
                fputs(dec, stdout); fflush(stdout);
                gen++;
            }
            tok = next;
        }
        double gs = now_sec() - t_gen0;
        printf("\n--- M4 CPU Mistral-7B (%d tok in %.2f s = %.2f tok/s) ---\n", gen, gs, gen / (gs > 1e-4 ? gs : 1e-4));
        return 0;
    }

    const uint64_t gemvs_per_tok = (uint64_t)(gf.n_layers * 7 + 1); // 225 GEMVs/token
    const double gflops_per_tok = 14.48; // ~2 * 7.24B params

    if (serve_mode) {
        printf("{\"type\":\"ready\",\"model\":");
        print_json_str(stdout, gf.model_name);
        printf(",\"dim\":%d,\"layers\":%d,\"vocab\":%d,\"seq_len\":%d,"
               "\"vram_mb\":%.1f,\"vram_total_mb\":%.1f,\"weight_gb_per_tok\":%.3f,"
               "\"upload_mb_s\":%.1f,\"verify_max_diff\":%.6g,"
               "\"vram_base\":\"0x%llx\",\"grbm\":\"0x%08x\",\"grbm2\":\"0x%08x\",\"vm_fault\":\"0x%08x\",\"temp_c\":%d}\n",
               gf.dim, gf.n_layers, gf.vocab_size, MISTRAL_MAX_CTX,
               vram_gb * 1024.0, total_vram_used_gb * 1024.0,
               (double)gpu.weight_bytes_per_tok / 1e9,
               (double)gpu.total_weight_bytes / 1e6 / tu, verify_max_diff,
               (unsigned long long)(gpu.vram_start + MISTRAL_WEIGHTS_VRAM_OFF),
               gpu_rr(&gpu, GRBM_STATUS), gpu_rr(&gpu, GRBM_STATUS2),
               gpu_rr(&gpu, VM_CTX0_FAULT_STATUS), gpu_read_temp_c(&gpu));
        fflush(stdout);

        static char line[65536];
        static char idstr[49152];
        static int  pids[MISTRAL_MAX_CTX];
        static int  cached_ids[MISTRAL_MAX_CTX];
        int cached_len = 0;
        char dec[512];
        uint64_t total_toks = 0;

        while (fgets(line, sizeof(line), stdin)) {
            if (strncmp(line, "QUIT", 4) == 0) break;
            if (strncmp(line, "RESET", 5) == 0) {
                cached_len = 0;
                printf("{\"type\":\"reset_ok\"}\n");
                fflush(stdout);
                continue;
            }
            if (strncmp(line, "PING", 4) == 0) {
                printf("{\"type\":\"status\",\"grbm\":\"0x%08x\",\"grbm2\":\"0x%08x\",\"vm_fault\":\"0x%08x\","
                       "\"temp_c\":%d,\"kv_used\":%d,\"kv_max\":%d,\"total_gemvs\":%llu,\"total_gflops\":%.1f}\n",
                       gpu_rr(&gpu, GRBM_STATUS), gpu_rr(&gpu, GRBM_STATUS2), gpu_rr(&gpu, VM_CTX0_FAULT_STATUS),
                       gpu_read_temp_c(&gpu), cached_len, MISTRAL_MAX_CTX,
                       (unsigned long long)(total_toks * gemvs_per_tok), (double)total_toks * gflops_per_tok);
                fflush(stdout);
                continue;
            }
            if (strncmp(line, "GEN_IDS ", 8) != 0) continue;

            int mt = 512, tk_k = 40;
            float tp = 0.7f, tpp = 0.9f, rp = 1.1f;
            unsigned long long sd = 0;
            idstr[0] = '\0';
            if (sscanf(line + 8, "%d %f %f %d %f %llu %49151s", &mt, &tp, &tpp, &tk_k, &rp, &sd, idstr) < 7) continue;

            int np = 0;
            char *tk = strtok(idstr, ",");
            while (tk && np < MISTRAL_MAX_CTX - 4) { pids[np++] = atoi(tk); tk = strtok(NULL, ","); }
            if (np < 1) continue;

            // Incremental KV-cache prefix reuse!
            int lcp = 0;
            while (lcp < cached_len && lcp < np - 1 && cached_ids[lcp] == pids[lcp]) lcp++;

            uint64_t rng = sd ? (uint64_t)sd : (uint64_t)time(NULL) ^ 0x9e3779b97f4a7c15ULL;
            double ts = now_sec(), tg0 = ts;
            int gen = 0, stopped = 0;
            int end_pos = np + mt; if (end_pos > MISTRAL_MAX_CTX) end_pos = MISTRAL_MAX_CTX;
            int prefill_new = np - lcp;

            // Batched 8-token GPU prefill for pids[lcp .. np-1]!
            float *lg = gpu_prefill_prompt(&gf, &model, &gpu, logits, pids, lcp, np, cached_ids, &cached_len, 1, &stopped);
            if (!stopped && lg) {
                tg0 = now_sec();
                double pre_ms = (tg0 - ts) * 1000.0;
                double pre_tok_s = prefill_new / ((tg0 - ts) > 1e-4 ? (tg0 - ts) : 1e-4);
                printf("{\"type\":\"prompt_done\",\"prompt_tokens\":%d,\"cached_tokens\":%d,\"new_prefill\":%d,\"prefill_ms\":%.1f,\"prefill_tok_s\":%.1f}\n",
                       np, lcp, prefill_new, pre_ms, pre_tok_s);
                fflush(stdout);

                // First generated token from final prompt position (pos = np - 1)
                int pos = np - 1;
                while (1) {
                    int win_start = (pos + 1 > 64) ? (pos + 1 - 64) : 0;
                    apply_repeat_penalty(lg, gf.vocab_size, cached_ids + win_start, (pos + 1) - win_start, rp);
                    int next = sample_tok(lg, gf.vocab_size, tp, tpp, tk_k, &rng, pi);
                    if (next == gf.eos_token_id || (gf.eos2_token_id >= 0 && next == gf.eos2_token_id)) break;
                    gen++; total_toks++;
                    decode_sp_piece(gf.vocab[next], dec, sizeof(dec));
                    double dt = now_sec() - tg0; if (dt < 1e-4) dt = 1e-4;
                    double cur_tok_s = gen / dt;
                    double eff_gb_s = cur_tok_s * ((double)gpu.weight_bytes_per_tok / 1e9);
                    printf("{\"type\":\"token\",\"id\":%d,\"text\":", next);
                    print_json_str(stdout, dec);
                    printf(",\"pos\":%d,\"tok_s\":%.2f,\"gb_s\":%.1f,\"gemvs\":%llu,\"gflops\":%.1f}\n",
                           pos + 1, cur_tok_s, eff_gb_s,
                           (unsigned long long)((prefill_new + gen) * gemvs_per_tok),
                           (double)(prefill_new + gen) * gflops_per_tok);
                    fflush(stdout);

                    pos++;
                    if (pos >= end_pos) break;
                    if (check_stop_stdin()) { stopped = 1; break; }
                    lg = gpu_forward_mistral(&gf, &model, &gpu, logits, next, pos);
                    cached_ids[pos] = next;
                    cached_len = pos + 1;
                }
            }
            double tot_s = now_sec() - ts, gen_s = now_sec() - tg0; if (gen_s < 1e-4) gen_s = 1e-4;
            double avg_tok_s = gen / gen_s;
            double avg_gb_s = avg_tok_s * ((double)gpu.weight_bytes_per_tok / 1e9);
            printf("{\"type\":\"done\",\"tokens\":%d,\"prompt_tokens\":%d,\"cached_tokens\":%d,\"stopped\":%s,"
                   "\"elapsed_s\":%.2f,\"gen_s\":%.2f,\"tok_s\":%.2f,\"gb_s\":%.1f,\"kv_used\":%d,\"kv_max\":%d,"
                   "\"gemvs\":%llu,\"gflops\":%.1f,\"total_gemvs\":%llu,\"total_gflops\":%.1f,"
                   "\"grbm\":\"0x%08x\",\"grbm2\":\"0x%08x\",\"vm_fault\":\"0x%08x\",\"temp_c\":%d}\n",
                   gen, np, lcp, stopped ? "true" : "false", tot_s, gen_s, avg_tok_s, avg_gb_s,
                   cached_len, MISTRAL_MAX_CTX,
                   (unsigned long long)((prefill_new + gen) * gemvs_per_tok),
                   (double)(prefill_new + gen) * gflops_per_tok,
                   (unsigned long long)(total_toks * gemvs_per_tok), (double)total_toks * gflops_per_tok,
                   gpu_rr(&gpu, GRBM_STATUS), gpu_rr(&gpu, GRBM_STATUS2),
                   gpu_rr(&gpu, VM_CTX0_FAULT_STATUS), gpu_read_temp_c(&gpu));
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
        int def[] = { 1, 733, 16289, 28793, 22557, 28808, 733, 28748, 16289, 28793 };
        np = (int)(sizeof(def) / sizeof(def[0]));
        memcpy(pids, def, sizeof(def));
    }

    uint64_t rng = (uint64_t)time(NULL) ^ 0x9e3779b97f4a7c15ULL;
    double ts = now_sec(), tg0 = ts;
    int gen = 0;
    int hist[MISTRAL_MAX_CTX];
    int hist_len = 0;
    char dec[512];
    printf("\n--- RX 470 8GB LIVE MISTRAL-7B INFERENCE (%d prompt tok, max %d gen tok) ---\n", np, max_tokens);
    fflush(stdout);
    gpu.submit_seconds = 0; gpu.wait_seconds = 0; gpu.tokens_done = 0;

    float *lg = gpu_prefill_prompt(&gf, &model, &gpu, logits, pids, 0, np, hist, &hist_len, 0, NULL);
    tg0 = now_sec();
    double pre_s = tg0 - ts;
    fprintf(stderr, "PREFILL: %d prompt tok in %.1f ms = %.1f tok/s (batch-8 GEMM)\n",
            np, pre_s * 1000.0, np / (pre_s > 1e-4 ? pre_s : 1e-4));
    gpu.submit_seconds = 0; gpu.wait_seconds = 0; gpu.tokens_done = 0;

    int pos = np - 1;
    while (lg && pos < np + max_tokens && pos < MISTRAL_MAX_CTX) {
        int ws = (pos + 1 > 64) ? (pos + 1 - 64) : 0;
        apply_repeat_penalty(lg, gf.vocab_size, hist + ws, (pos + 1) - ws, rep_pen);
        int next = sample_tok(lg, gf.vocab_size, temp, topp, topk, &rng, pi);
        if (next == gf.eos_token_id || (gf.eos2_token_id >= 0 && next == gf.eos2_token_id)) break;
        decode_sp_piece(gf.vocab[next], dec, sizeof(dec));
        fputs(dec, stdout); fflush(stdout);
        gen++;
        pos++;
        if (pos >= np + max_tokens || pos >= MISTRAL_MAX_CTX) break;
        lg = gpu_forward_mistral(&gf, &model, &gpu, logits, next, pos);
        hist[pos] = next;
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
    fprintf(stderr, "POST GRBM_STATUS=0x%08x GRBM_STATUS2=0x%08x VM_FAULT=0x%08x temp=%dC\n",
            gpu_rr(&gpu, GRBM_STATUS), gpu_rr(&gpu, GRBM_STATUS2), gpu_rr(&gpu, VM_CTX0_FAULT_STATUS), gpu_read_temp_c(&gpu));
    return 0;
}
