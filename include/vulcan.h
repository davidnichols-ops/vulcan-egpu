// vulcan.h — Single-header C11 userspace compute runtime for AMD Polaris (GCN3 / gfx803)
// eGPUs on Apple Silicon via PCIDriverKit + Apple DART zero-copy DMA.
//
// Zero external dependencies beyond macOS IOKit + CoreFoundation:
//   clang -O3 -Iinclude my_app.c -framework IOKit -framework CoreFoundation -o my_app
//   codesign --force --sign - --entitlements amd-bridge/host/VulcanAMDBridge.entitlements.plist my_app
//
// Environment variables:
//   VULCAN_DEXT_BUNDLE_ID  Override the DriverKit service CFBundleIdentifier
//                          (default: "com.davidnicholsops.vulcan.amdrx580")
//   VULCAN_ROOT            Override repository root path discovery
//
// MIT License — see LICENSE in repository root.

#ifndef VULCAN_H
#define VULCAN_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <limits.h>
#include <sys/stat.h>
#include <mach-o/dyld.h>
#include <IOKit/IOKitLib.h>
#include <CoreFoundation/CoreFoundation.h>

#ifdef __cplusplus
extern "C" {
#endif

// ─── Configuration & Default Constants ────────────────────────────────────────

#define VULCAN_DEFAULT_DEXT_BUNDLE_ID "com.davidnicholsops.vulcan.amdrx580"

// DriverKit IOUserClient scalar method selectors (amd-bridge/dext/)
enum {
    VULCAN_SEL_READ_BAR0_32       = 1,
    VULCAN_SEL_READ_REG_32        = 4,
    VULCAN_SEL_WRITE_BAR0_32      = 11,
    VULCAN_SEL_WRITE_REG_32_RAW   = 12,
    VULCAN_SEL_DMA_ALLOC          = 13,
    VULCAN_SEL_DMA_FREE           = 17,
};

// Polaris 10 (gfx803) BAR5 MMIO register offsets
#define VULCAN_REG_SMC_IND_INDEX_0       0x06b0u
#define VULCAN_REG_SMC_IND_DATA_0        0x06b4u
#define VULCAN_SMC_CG_MULT_THERMAL_STAT  0xc0300008u

#define VULCAN_REG_SRBM_GFX_CNTL         0x0e44u
#define VULCAN_REG_MC_VM_FB_LOCATION     0x2024u
#define VULCAN_REG_VM_INVALIDATE_REQ     (0x051eu * 4u)
#define VULCAN_REG_VM_CTX0_FAULT_STATUS  (0x0536u * 4u)
#define VULCAN_REG_HDP_INVALIDATE        0x2f30u
#define VULCAN_REG_HDP_FLUSH             0x5480u
#define VULCAN_REG_GRBM_CNTL             0x8000u
#define VULCAN_REG_GRBM_STATUS2          0x8008u
#define VULCAN_REG_GRBM_STATUS           0x8010u
#define VULCAN_REG_CP_ME_CNTL            0x86d8u
#define VULCAN_REG_CP_RB0_RPTR           0x8700u
#define VULCAN_REG_CP_RB_WPTR_DELAY      0x8704u
#define VULCAN_REG_SH_MEM_BASES          0x8c28u
#define VULCAN_REG_SH_MEM_APE1_BASE      0x8c2cu
#define VULCAN_REG_SH_MEM_APE1_LIMIT     0x8c30u
#define VULCAN_REG_SH_MEM_CONFIG         0x8c34u
#define VULCAN_REG_CP_RB0_BASE           0xc100u
#define VULCAN_REG_CP_RB0_CNTL           0xc104u
#define VULCAN_REG_CP_RB0_RPTR_ADDR      0xc10cu
#define VULCAN_REG_CP_RB0_RPTR_ADDR_HI   0xc110u
#define VULCAN_REG_CP_RB0_WPTR           0xc114u
#define VULCAN_REG_CP_RB_WPTR_POLL_LO    0xc118u
#define VULCAN_REG_CP_RB_WPTR_POLL_HI    0xc11cu
#define VULCAN_REG_CP_DEVICE_ID          0xc12cu
#define VULCAN_REG_CP_ENDIAN_SWAP        0xc140u
#define VULCAN_REG_CP_RB_VMID            0xc144u
#define VULCAN_REG_CP_RB_DOORBELL_CNTL   0xc164u
#define VULCAN_REG_CP_MAX_CONTEXT        0xc2b8u
#define VULCAN_REG_CP_RB0_BASE_HI        0xc2c4u
#define VULCAN_REG_SDMA0_GFX_RB_RPTR     0xd20cu
#define VULCAN_REG_SDMA0_GFX_RB_WPTR     0xd210u

// SDMA0 packet opcodes
#define VULCAN_SDMA_OP_NOP               0u
#define VULCAN_SDMA_OP_COPY              1u
#define VULCAN_SDMA_SUBOP_COPY_LINEAR    0u
#define VULCAN_SDMA_OP_FENCE             5u

// PM4 PACKET3 helpers
#define VULCAN_PACKET3(op, n)            ((3u << 30) | (((op) & 0xffu) << 8) | (((n) & 0x3fffu) << 16))
#define VULCAN_PACKET3_COMPUTE(op, n)    (VULCAN_PACKET3((op), (n)) | (1u << 1))
#define VULCAN_PACKET3_NOP_1DW           0xffff1000u
#define VULCAN_PKT3_DISPATCH_DIRECT      0x15u
#define VULCAN_PKT3_CONTEXT_CONTROL      0x28u
#define VULCAN_PKT3_WRITE_DATA           0x37u
#define VULCAN_PKT3_EVENT_WRITE          0x46u
#define VULCAN_PKT3_ACQUIRE_MEM          0x58u
#define VULCAN_PKT3_SET_SH_REG           0x76u
#define VULCAN_SH_REG_START              0x2c00u

#define VULCAN_mmCOMPUTE_START_X                0x2e04u
#define VULCAN_mmCOMPUTE_NUM_THREAD_X           0x2e07u
#define VULCAN_mmCOMPUTE_PGM_LO                 0x2e0cu
#define VULCAN_mmCOMPUTE_PGM_RSRC1              0x2e12u
#define VULCAN_mmCOMPUTE_STATIC_THREAD_MGMT_SE0 0x2e16u
#define VULCAN_mmCOMPUTE_USER_DATA_0            0x2e40u

// Zero-copy 4 MiB Host RAM DMA & BAR0 layout (mapped at GPU GART VA 0x00800000)
#define VULCAN_HOST_DMA_SIZE             (4u * 1024u * 1024u)
#define VULCAN_HOST_GART_VA              0x00800000ULL
#define VULCAN_GART_TABLE_BAR0           0x0f000000u
#define VULCAN_PTE_SYSTEM_RWX_SNOOP      0x77ULL

#define VULCAN_HOST_FENCE_OFF            0x050000u
#define VULCAN_HOST_CP_RING_OFF          0x080000u
#define VULCAN_HOST_CP_RING_DWORDS       65536u      // 256 KiB ring in Host RAM
#define VULCAN_HOST_CP_RING_BUFSZ        15u
#define VULCAN_HOST_STAGING_OFF          0x100000u   // 2 MiB SDMA staging window
#define VULCAN_HOST_STAGING_MAX          (2u * 1024u * 1024u)
#define VULCAN_HOST_SDMA_FENCE_OFF       0x380000u

#define VULCAN_SDMA_RING_BAR0            0x02000000u
#define VULCAN_SDMA_RING_DWORDS          1024u
#define VULCAN_SHADER_BASE_BAR0          0x02240000u
#define VULCAN_SHADER_SLOT_STRIDE        0x2000u     // 8 KiB (2,048 dwords) per slot
#define VULCAN_SHADER_MAX_SLOTS          32u

// Safe general-purpose VRAM allocation start (above 256 MiB BAR0 aperture)
#define VULCAN_VRAM_USER_BASE_OFF        0x10000000ULL

// ─── Data Types ───────────────────────────────────────────────────────────────

typedef struct {
    io_connect_t conn;
    uint64_t     vram_start;       // 64-bit MC base address of VRAM (e.g. 0x00f400000000)
    uint64_t     vram_size_bytes;  // Total GDDR5 capacity in bytes (e.g. 8 GiB)
    uint8_t     *host_ptr;         // 4 MiB zero-copy Mac Host RAM mapped at VULCAN_HOST_GART_VA
    uint32_t     cp_wptr;          // Current CP_RB0 write pointer (dwords)
    uint32_t     sdma_wptr_dw;     // Current SDMA0 ring write pointer (dwords)
    uint32_t     fence_seq;        // Monotonic hardware fence sequence counter
    uint32_t     pending_dwords;   // Staged PM4 dwords waiting for vulcan_submit_and_wait()
} VulcanDevice;

typedef struct {
    uint64_t shader_mc;            // MC address returned by vulcan_upload_shader()
    uint32_t groups_x;             // Workgroups in X (required >= 1)
    uint32_t groups_y;             // Workgroups in Y (0 -> 1)
    uint32_t groups_z;             // Workgroups in Z (0 -> 1)
    uint32_t threads_x;            // Threads per workgroup in X (0 -> 64)
    uint32_t threads_y;            // Threads per workgroup in Y (0 -> 1)
    uint32_t threads_z;            // Threads per workgroup in Z (0 -> 1)
    uint32_t vgprs;                // VGPRs per thread (rounded up to multiple of 4; 0 -> 16)
    uint32_t sgprs;                // SGPRs per wave (rounded up to multiple of 8; 0 -> 16)
    uint32_t lds_bytes;            // On-chip LDS bytes per workgroup (rounded up to 512B; 0 -> 0)
    uint32_t user_data[16];        // COMPUTE_USER_DATA_0..15
    uint32_t user_data_count;      // Number of user data SGPRs (0..16)
    bool     enable_tgid_x;        // Hardware loads workgroup X into s[user_data_count]
    bool     enable_tgid_y;        // Hardware loads workgroup Y into next SGPR
    bool     enable_tgid_z;        // Hardware loads workgroup Z into next SGPR
} VulcanDispatch;

typedef struct {
    uint32_t grbm_status;
    uint32_t grbm_status2;
    uint32_t vm_fault_status;
    int      temp_c;
    uint32_t vram_mb;
} VulcanHealth;

// ─── Utility Helpers ──────────────────────────────────────────────────────────

static inline double vulcan_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline const char *vulcan_dext_bundle_id(void) {
    const char *env = getenv("VULCAN_DEXT_BUNDLE_ID");
    return (env && env[0]) ? env : VULCAN_DEFAULT_DEXT_BUNDLE_ID;
}

// Discover repository root via VULCAN_ROOT, executable ancestor walk, or cwd.
static inline int vulcan_repo_root(char *out, size_t out_len) {
    if (!out || out_len < 2) return -1;
    const char *env = getenv("VULCAN_ROOT");
    if (env && env[0]) {
        snprintf(out, out_len, "%s", env);
        return 0;
    }
    char exe[PATH_MAX], resolved[PATH_MAX];
    uint32_t sz = (uint32_t)sizeof(exe);
    if (_NSGetExecutablePath(exe, &sz) == 0 && realpath(exe, resolved) != NULL) {
        char cur[PATH_MAX];
        snprintf(cur, sizeof(cur), "%s", resolved);
        for (int depth = 0; depth < 8; depth++) {
            char *slash = strrchr(cur, '/');
            if (!slash || slash == cur) break;
            *slash = '\0';
            char probe[PATH_MAX];
            struct stat st;
            snprintf(probe, sizeof(probe), "%s/amd-bridge", cur);
            if (stat(probe, &st) == 0 && S_ISDIR(st.st_mode)) {
                snprintf(out, out_len, "%s", cur);
                return 0;
            }
        }
    }
    if (getcwd(out, out_len) != NULL) return 0;
    return -1;
}

// ─── Low-Level MMIO & BAR0 Access ─────────────────────────────────────────────

static inline int vulcan_rr32_checked(const VulcanDevice *dev, uint32_t reg_off, uint32_t *val_out) {
    uint64_t in = reg_off, out = 0;
    uint32_t oc = 1;
    kern_return_t kr = IOConnectCallScalarMethod(dev->conn, VULCAN_SEL_READ_REG_32, &in, 1, &out, &oc);
    if (kr != KERN_SUCCESS) return -1;
    *val_out = (uint32_t)out;
    return 0;
}

static inline uint32_t vulcan_rr32(const VulcanDevice *dev, uint32_t reg_off) {
    uint32_t v = 0;
    if (vulcan_rr32_checked(dev, reg_off, &v) != 0) {
        fprintf(stderr, "[vulcan] rr32(0x%04x) failed\n", reg_off);
    }
    return v;
}

static inline int vulcan_wr32(const VulcanDevice *dev, uint32_t reg_off, uint32_t val) {
    uint64_t in[2] = { reg_off, val };
    uint32_t oc = 0;
    kern_return_t kr = IOConnectCallScalarMethod(dev->conn, VULCAN_SEL_WRITE_REG_32_RAW, in, 2, NULL, &oc);
    return (kr == KERN_SUCCESS) ? 0 : -1;
}

static inline int vulcan_rb0_32(const VulcanDevice *dev, uint32_t bar0_off, uint32_t *val_out) {
    uint64_t in = bar0_off, out[2] = {0};
    uint32_t oc = 2;
    kern_return_t kr = IOConnectCallScalarMethod(dev->conn, VULCAN_SEL_READ_BAR0_32, &in, 1, out, &oc);
    if (kr != KERN_SUCCESS) return -1;
    *val_out = (uint32_t)out[0];
    return 0;
}

static inline int vulcan_wb0_32(const VulcanDevice *dev, uint32_t bar0_off, uint32_t val) {
    uint64_t in[2] = { bar0_off, val }, out[2] = {0};
    uint32_t oc = 2;
    kern_return_t kr = IOConnectCallScalarMethod(dev->conn, VULCAN_SEL_WRITE_BAR0_32, in, 2, out, &oc);
    return (kr == KERN_SUCCESS) ? 0 : -1;
}

static inline void vulcan_hdp_sync(const VulcanDevice *dev) {
    (void)vulcan_wr32(dev, VULCAN_REG_HDP_FLUSH, 1);
    (void)vulcan_rr32(dev, VULCAN_REG_HDP_FLUSH);
    (void)vulcan_wr32(dev, VULCAN_REG_HDP_INVALIDATE, 1);
    (void)vulcan_rr32(dev, VULCAN_REG_HDP_INVALIDATE);
}

static inline uint64_t vulcan_vram_mc(const VulcanDevice *dev, uint64_t vram_offset) {
    return dev->vram_start + vram_offset;
}

// ─── Telemetry & Health ───────────────────────────────────────────────────────

static inline int vulcan_read_temp_c(const VulcanDevice *dev) {
    (void)vulcan_wr32(dev, VULCAN_REG_SMC_IND_INDEX_0, VULCAN_SMC_CG_MULT_THERMAL_STAT);
    uint32_t therm = vulcan_rr32(dev, VULCAN_REG_SMC_IND_DATA_0);
    return (int)((therm >> 9) & 0x1ffu);
}

static inline void vulcan_read_health(const VulcanDevice *dev, VulcanHealth *out) {
    memset(out, 0, sizeof(*out));
    out->grbm_status     = vulcan_rr32(dev, VULCAN_REG_GRBM_STATUS);
    out->grbm_status2    = vulcan_rr32(dev, VULCAN_REG_GRBM_STATUS2);
    out->vm_fault_status = vulcan_rr32(dev, VULCAN_REG_VM_CTX0_FAULT_STATUS);
    out->temp_c          = vulcan_read_temp_c(dev);
    out->vram_mb         = (uint32_t)(dev->vram_size_bytes / (1024ULL * 1024ULL));
}

// ─── Device Lifecycle ─────────────────────────────────────────────────────────

static inline int vulcan_open(VulcanDevice *dev) {
    memset(dev, 0, sizeof(*dev));

    const char *bundle_id = vulcan_dext_bundle_id();
    CFStringRef target_id = CFStringCreateWithCString(kCFAllocatorDefault, bundle_id, kCFStringEncodingUTF8);
    if (!target_id) return -1;

    io_iterator_t iter = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUserService"), &iter) != KERN_SUCCESS) {
        CFRelease(target_id);
        return -1;
    }

    io_service_t svc = 0, cand = 0;
    while ((cand = IOIteratorNext(iter))) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(cand, CFSTR("CFBundleIdentifier"), kCFAllocatorDefault, 0);
        int match = v && CFGetTypeID(v) == CFStringGetTypeID() &&
                    CFStringCompare((CFStringRef)v, target_id, 0) == kCFCompareEqualTo;
        if (v) CFRelease(v);
        if (match) { svc = cand; break; }
        IOObjectRelease(cand);
    }
    IOObjectRelease(iter);
    CFRelease(target_id);

    if (!svc) {
        fprintf(stderr, "[vulcan] DriverKit service '%s' not found. Is the dext loaded?\n", bundle_id);
        return -1;
    }

    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &dev->conn);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS) {
        fprintf(stderr, "[vulcan] IOServiceOpen failed (0x%x)\n", kr);
        return -1;
    }

    uint32_t fb_loc = vulcan_rr32(dev, VULCAN_REG_MC_VM_FB_LOCATION);
    uint32_t fb_base = fb_loc & 0xffffu;
    uint32_t fb_top  = (fb_loc >> 16) & 0xffffu;
    dev->vram_start = ((uint64_t)fb_base) << 24;
    if (!dev->vram_start || fb_top < fb_base) {
        fprintf(stderr, "[vulcan] GPU VRAM uninitialized (MC_VM_FB_LOCATION=0x%08x). Run scripts/vulcan-unlock.sh first.\n", fb_loc);
        IOServiceClose(dev->conn);
        dev->conn = 0;
        return -1;
    }
    dev->vram_size_bytes = ((uint64_t)(fb_top - fb_base + 1u)) << 24;

    // Allocate 4 MiB DART zero-copy Host RAM buffer and map into GPU GART
    uint64_t alloc_in = VULCAN_HOST_DMA_SIZE, alloc_out[12] = {0};
    uint32_t oc = 12;
    kr = IOConnectCallScalarMethod(dev->conn, VULCAN_SEL_DMA_ALLOC, &alloc_in, 1, alloc_out, &oc);
    if (kr != KERN_SUCCESS || alloc_out[0] < VULCAN_HOST_DMA_SIZE || alloc_out[3] == 0) {
        fprintf(stderr, "[vulcan] kDmaAlloc failed (kr=0x%x)\n", kr);
        IOServiceClose(dev->conn);
        dev->conn = 0;
        return -1;
    }

    mach_vm_address_t addr = 0;
    mach_vm_size_t len = 0;
    kr = IOConnectMapMemory64(dev->conn, 0, mach_task_self(), &addr, &len, kIOMapAnywhere);
    if (kr != KERN_SUCCESS || !addr || len < VULCAN_HOST_DMA_SIZE) {
        fprintf(stderr, "[vulcan] IOConnectMapMemory64 failed (kr=0x%x)\n", kr);
        IOServiceClose(dev->conn);
        dev->conn = 0;
        return -1;
    }
    dev->host_ptr = (uint8_t *)(uintptr_t)addr;

    uint32_t seg_count = (uint32_t)alloc_out[3], mapped = 0;
    for (uint32_t s = 0; s < seg_count && s < 4; s++) {
        uint64_t seg_iova = alloc_out[4 + s * 2];
        uint64_t seg_len  = alloc_out[5 + s * 2];
        for (uint64_t p = 0; p < seg_len && mapped < (VULCAN_HOST_DMA_SIZE / 4096u); p += 4096u) {
            uint64_t pte = ((seg_iova + p) & 0x0000fffffffff000ULL) | VULCAN_PTE_SYSTEM_RWX_SNOOP;
            uint32_t pte_bar0 = VULCAN_GART_TABLE_BAR0 + ((uint32_t)(VULCAN_HOST_GART_VA / 4096ULL) + mapped) * 8u;
            (void)vulcan_wb0_32(dev, pte_bar0, (uint32_t)pte);
            (void)vulcan_wb0_32(dev, pte_bar0 + 4u, (uint32_t)(pte >> 32));
            mapped++;
        }
    }
    vulcan_hdp_sync(dev);
    (void)vulcan_wr32(dev, VULCAN_REG_VM_INVALIDATE_REQ, 1);
    (void)vulcan_rr32(dev, VULCAN_REG_VM_INVALIDATE_REQ);

    // Configure GCN3 flat memory addressing
    (void)vulcan_wr32(dev, VULCAN_REG_SRBM_GFX_CNTL, 0);
    (void)vulcan_wr32(dev, VULCAN_REG_SH_MEM_CONFIG, (3u << 3) | (1u << 5) | (3u << 8));
    (void)vulcan_wr32(dev, VULCAN_REG_SH_MEM_BASES, 0x60006000u);
    (void)vulcan_wr32(dev, VULCAN_REG_SH_MEM_APE1_BASE, 1);
    (void)vulcan_wr32(dev, VULCAN_REG_SH_MEM_APE1_LIMIT, 0);

    // Initialize 256 KiB zero-copy CP_RB0 command ring in Mac Host RAM
    (void)vulcan_wr32(dev, VULCAN_REG_CP_ME_CNTL, vulcan_rr32(dev, VULCAN_REG_CP_ME_CNTL) | 0x15000000u);
    (void)vulcan_wr32(dev, VULCAN_REG_GRBM_CNTL, 0xffu);
    uint32_t *ring = (uint32_t *)(dev->host_ptr + VULCAN_HOST_CP_RING_OFF);
    for (uint32_t i = 0; i < VULCAN_HOST_CP_RING_DWORDS; i++) ring[i] = VULCAN_PACKET3_NOP_1DW;
    memset(dev->host_ptr + VULCAN_HOST_FENCE_OFF, 0, 512);
    __sync_synchronize();

    uint64_t ring_va  = VULCAN_HOST_GART_VA + VULCAN_HOST_CP_RING_OFF;
    uint64_t rptr_va  = VULCAN_HOST_GART_VA + VULCAN_HOST_FENCE_OFF + 0x100u;
    uint64_t wpoll_va = VULCAN_HOST_GART_VA + VULCAN_HOST_FENCE_OFF + 0x108u;
    uint32_t rb_cntl  = (VULCAN_HOST_CP_RING_BUFSZ & 0x3fu) |
                        ((VULCAN_HOST_CP_RING_BUFSZ - 2u) << 8) |
                        (3u << 15) | (1u << 22);

    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB_WPTR_DELAY, 0);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB_VMID, 0);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB0_CNTL, rb_cntl);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB0_CNTL, rb_cntl | 0x80000000u);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB0_WPTR, 0);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB0_RPTR_ADDR, (uint32_t)(rptr_va & 0xfffffffcu));
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB0_RPTR_ADDR_HI, (uint32_t)((rptr_va >> 32) & 0xffu));
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB_WPTR_POLL_LO, (uint32_t)wpoll_va);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB_WPTR_POLL_HI, (uint32_t)(wpoll_va >> 32));
    usleep(2000);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB0_CNTL, rb_cntl);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB0_BASE, (uint32_t)((ring_va >> 8) & 0xffffffffu));
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB0_BASE_HI, (uint32_t)(ring_va >> 40));
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB_DOORBELL_CNTL, 0);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_MAX_CONTEXT, 7);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_ENDIAN_SWAP, 0);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_DEVICE_ID, 1);
    (void)vulcan_wr32(dev, VULCAN_REG_CP_ME_CNTL, vulcan_rr32(dev, VULCAN_REG_CP_ME_CNTL) & ~0x15000000u);
    usleep(2000);

    dev->cp_wptr      = 0;
    dev->sdma_wptr_dw = (vulcan_rr32(dev, VULCAN_REG_SDMA0_GFX_RB_WPTR) / 4u) % VULCAN_SDMA_RING_DWORDS;
    dev->fence_seq    = 0x1000u;

    // One-time static COMPUTE_* SH register initialization + live CP ring fence verify
    uint32_t coher_all = (1u << 18) | (1u << 22) | (1u << 23) | (1u << 27) | (1u << 29);
    uint64_t fence_va  = VULCAN_HOST_GART_VA + VULCAN_HOST_FENCE_OFF;
    volatile uint32_t *fence_ptr = (volatile uint32_t *)(dev->host_ptr + VULCAN_HOST_FENCE_OFF);
    uint32_t seq = ++dev->fence_seq;
    *fence_ptr = 0;
    __sync_synchronize();

    uint32_t pkts[96];
    int n = 0;
    pkts[n++] = VULCAN_PACKET3(VULCAN_PKT3_CONTEXT_CONTROL, 1);
    pkts[n++] = 0x80000000u; pkts[n++] = 0x80000000u;
    pkts[n++] = VULCAN_PACKET3(VULCAN_PKT3_ACQUIRE_MEM, 5);
    pkts[n++] = coher_all; pkts[n++] = 0xffffffffu; pkts[n++] = 0xffu;
    pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0x0au;
    pkts[n++] = VULCAN_PACKET3_COMPUTE(VULCAN_PKT3_SET_SH_REG, 8);
    pkts[n++] = VULCAN_mmCOMPUTE_START_X - VULCAN_SH_REG_START;
    pkts[n++] = 0; pkts[n++] = 0; pkts[n++] = 0;
    pkts[n++] = 64; pkts[n++] = 1; pkts[n++] = 1; pkts[n++] = 0; pkts[n++] = 0;
    pkts[n++] = VULCAN_PACKET3_COMPUTE(VULCAN_PKT3_SET_SH_REG, 10);
    pkts[n++] = VULCAN_mmCOMPUTE_PGM_LO - VULCAN_SH_REG_START;
    for (int i = 0; i < 10; i++) pkts[n++] = 0;
    pkts[n++] = VULCAN_PACKET3_COMPUTE(VULCAN_PKT3_SET_SH_REG, 16);
    pkts[n++] = VULCAN_mmCOMPUTE_STATIC_THREAD_MGMT_SE0 - VULCAN_SH_REG_START;
    pkts[n++] = 0xffffffffu; pkts[n++] = 0xffffffffu; pkts[n++] = 0;
    pkts[n++] = 0xffffffffu; pkts[n++] = 0xffffffffu;
    for (int i = 0; i < 11; i++) pkts[n++] = 0;
    pkts[n++] = VULCAN_PACKET3(VULCAN_PKT3_WRITE_DATA, 3);
    pkts[n++] = (5u << 8) | (1u << 20);
    pkts[n++] = (uint32_t)fence_va;
    pkts[n++] = (uint32_t)(fence_va >> 32);
    pkts[n++] = seq;
    while (n % 8 != 0) pkts[n++] = VULCAN_PACKET3_NOP_1DW;

    for (int i = 0; i < n; i++) ring[i] = pkts[i];
    __sync_synchronize();
    dev->cp_wptr = (uint32_t)n;
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB0_WPTR, dev->cp_wptr);

    double t0 = vulcan_now_sec();
    while (*fence_ptr != seq) {
        if (vulcan_now_sec() - t0 > 5.0) {
            fprintf(stderr, "[vulcan] CP_RB0 init fence timeout\n");
            return -1;
        }
    }
    return 0;
}

static inline void vulcan_close(VulcanDevice *dev) {
    if (!dev || !dev->conn) return;
    if (dev->host_ptr) {
        IOConnectUnmapMemory64(dev->conn, 0, mach_task_self(), (mach_vm_address_t)(uintptr_t)dev->host_ptr);
        dev->host_ptr = NULL;
    }
    uint32_t oc = 0;
    (void)IOConnectCallScalarMethod(dev->conn, VULCAN_SEL_DMA_FREE, NULL, 0, NULL, &oc);
    IOServiceClose(dev->conn);
    dev->conn = 0;
}

// ─── SDMA0 High-Speed Bulk DMA (Host RAM <-> GDDR5 VRAM) ─────────────────────

static inline int vulcan_sdma_copy_chunk(VulcanDevice *dev, uint64_t src_va, uint64_t dst_va, uint32_t bytes) {
    volatile uint32_t *fence_ptr = (volatile uint32_t *)(dev->host_ptr + VULCAN_HOST_SDMA_FENCE_OFF);
    uint64_t fence_va = VULCAN_HOST_GART_VA + VULCAN_HOST_SDMA_FENCE_OFF;
    uint32_t seq = ++dev->fence_seq;
    *fence_ptr = 0;
    __sync_synchronize();

    uint32_t pkts[12] = {
        VULCAN_SDMA_OP_COPY | (VULCAN_SDMA_SUBOP_COPY_LINEAR << 8),
        bytes,
        0,
        (uint32_t)src_va, (uint32_t)(src_va >> 32),
        (uint32_t)dst_va, (uint32_t)(dst_va >> 32),
        VULCAN_SDMA_OP_NOP,
        VULCAN_SDMA_OP_FENCE,
        (uint32_t)fence_va, (uint32_t)(fence_va >> 32),
        seq,
    };
    for (int i = 0; i < 12; i++) {
        uint32_t idx = (dev->sdma_wptr_dw + (uint32_t)i) % VULCAN_SDMA_RING_DWORDS;
        (void)vulcan_wb0_32(dev, VULCAN_SDMA_RING_BAR0 + idx * 4u, pkts[i]);
    }
    vulcan_hdp_sync(dev);
    dev->sdma_wptr_dw = (dev->sdma_wptr_dw + 12u) % VULCAN_SDMA_RING_DWORDS;
    (void)vulcan_wr32(dev, VULCAN_REG_SDMA0_GFX_RB_WPTR, dev->sdma_wptr_dw * 4u);

    double t0 = vulcan_now_sec();
    while (*fence_ptr != seq) {
        if (vulcan_now_sec() - t0 > 5.0) {
            fprintf(stderr, "[vulcan] SDMA0 timeout (src=0x%llx dst=0x%llx bytes=%u)\n",
                    (unsigned long long)src_va, (unsigned long long)dst_va, bytes);
            return -1;
        }
    }
    return 0;
}

static inline int vulcan_sdma_upload(VulcanDevice *dev, uint64_t dst_mc, const void *src_host, size_t bytes) {
    const uint8_t *p = (const uint8_t *)src_host;
    size_t rem = bytes;
    uint64_t dst = dst_mc;
    uint64_t stage_va = VULCAN_HOST_GART_VA + VULCAN_HOST_STAGING_OFF;

    while (rem > 0) {
        uint32_t chunk = (rem > VULCAN_HOST_STAGING_MAX) ? VULCAN_HOST_STAGING_MAX : (uint32_t)rem;
        memcpy(dev->host_ptr + VULCAN_HOST_STAGING_OFF, p, chunk);
        if (vulcan_sdma_copy_chunk(dev, stage_va, dst, chunk) != 0) return -1;
        p += chunk;
        dst += chunk;
        rem -= chunk;
    }
    return 0;
}

static inline int vulcan_sdma_download(VulcanDevice *dev, void *dst_host, uint64_t src_mc, size_t bytes) {
    uint8_t *p = (uint8_t *)dst_host;
    size_t rem = bytes;
    uint64_t src = src_mc;
    uint64_t stage_va = VULCAN_HOST_GART_VA + VULCAN_HOST_STAGING_OFF;

    while (rem > 0) {
        uint32_t chunk = (rem > VULCAN_HOST_STAGING_MAX) ? VULCAN_HOST_STAGING_MAX : (uint32_t)rem;
        if (vulcan_sdma_copy_chunk(dev, src, stage_va, chunk) != 0) return -1;
        __sync_synchronize();
        memcpy(p, dev->host_ptr + VULCAN_HOST_STAGING_OFF, chunk);
        p += chunk;
        src += chunk;
        rem -= chunk;
    }
    return 0;
}

// ─── Shader Upload & Command Ring Dispatch ────────────────────────────────────

static inline uint64_t vulcan_upload_shader(VulcanDevice *dev, uint32_t slot,
                                            const uint32_t *code, uint32_t num_dwords) {
    if (slot >= VULCAN_SHADER_MAX_SLOTS || num_dwords * 4u > VULCAN_SHADER_SLOT_STRIDE) {
        fprintf(stderr, "[vulcan] invalid shader slot=%u or size=%u dw\n", slot, num_dwords);
        return 0;
    }
    uint32_t bar0 = VULCAN_SHADER_BASE_BAR0 + slot * VULCAN_SHADER_SLOT_STRIDE;
    for (uint32_t i = 0; i < num_dwords; i++) {
        (void)vulcan_wb0_32(dev, bar0 + i * 4u, code[i]);
    }
    vulcan_hdp_sync(dev);
    return dev->vram_start + (uint64_t)bar0;
}

static inline void vulcan_ring_push(VulcanDevice *dev, uint32_t dword) {
    uint32_t *ring = (uint32_t *)(dev->host_ptr + VULCAN_HOST_CP_RING_OFF);
    ring[dev->cp_wptr & (VULCAN_HOST_CP_RING_DWORDS - 1u)] = dword;
    dev->cp_wptr = (dev->cp_wptr + 1u) & (VULCAN_HOST_CP_RING_DWORDS - 1u);
    dev->pending_dwords++;
}

static inline void vulcan_barrier(VulcanDevice *dev) {
    uint32_t coher_all = (1u << 18) | (1u << 22) | (1u << 23) | (1u << 27) | (1u << 29);
    // CS_PARTIAL_FLUSH (0x07) + ACQUIRE_MEM full L1/L2 coherency
    vulcan_ring_push(dev, VULCAN_PACKET3(VULCAN_PKT3_EVENT_WRITE, 0));
    vulcan_ring_push(dev, 0x0407u);
    vulcan_ring_push(dev, VULCAN_PACKET3(VULCAN_PKT3_ACQUIRE_MEM, 5));
    vulcan_ring_push(dev, coher_all);
    vulcan_ring_push(dev, 0xffffffffu);
    vulcan_ring_push(dev, 0xffu);
    vulcan_ring_push(dev, 0);
    vulcan_ring_push(dev, 0);
    vulcan_ring_push(dev, 0x0au);
}

static inline int vulcan_dispatch(VulcanDevice *dev, const VulcanDispatch *d) {
    if (!d || !d->shader_mc || d->groups_x == 0 || d->user_data_count > 16) return -1;

    uint32_t gx = d->groups_x;
    uint32_t gy = d->groups_y ? d->groups_y : 1u;
    uint32_t gz = d->groups_z ? d->groups_z : 1u;
    uint32_t tx = d->threads_x ? d->threads_x : 64u;
    uint32_t ty = d->threads_y ? d->threads_y : 1u;
    uint32_t tz = d->threads_z ? d->threads_z : 1u;

    uint32_t vgpr_blocks = d->vgprs ? ((d->vgprs + 3u) / 4u - 1u) : 3u;
    uint32_t sgpr_blocks = d->sgprs ? ((d->sgprs + 7u) / 8u - 1u) : 1u;
    uint32_t lds_blocks  = (d->lds_bytes + 511u) / 512u; // 128 dwords = 512 bytes/unit on GFX8

    uint32_t rsrc1 = (vgpr_blocks & 0x3fu) | ((sgpr_blocks & 0xfu) << 6) | (0xc0u << 12) | (1u << 21);
    uint32_t rsrc2 = ((d->user_data_count & 0x1fu) << 1) |
                     (d->enable_tgid_x ? (1u << 7) : 0u) |
                     (d->enable_tgid_y ? (1u << 8) : 0u) |
                     (d->enable_tgid_z ? (1u << 9) : 0u) |
                     ((lds_blocks & 0x1ffu) << 15);

    // Workgroup thread dimensions
    vulcan_ring_push(dev, VULCAN_PACKET3_COMPUTE(VULCAN_PKT3_SET_SH_REG, 3));
    vulcan_ring_push(dev, VULCAN_mmCOMPUTE_NUM_THREAD_X - VULCAN_SH_REG_START);
    vulcan_ring_push(dev, tx);
    vulcan_ring_push(dev, ty);
    vulcan_ring_push(dev, tz);

    // Shader entry point + resource descriptors
    vulcan_ring_push(dev, VULCAN_PACKET3_COMPUTE(VULCAN_PKT3_SET_SH_REG, 2));
    vulcan_ring_push(dev, VULCAN_mmCOMPUTE_PGM_LO - VULCAN_SH_REG_START);
    vulcan_ring_push(dev, (uint32_t)(d->shader_mc >> 8));
    vulcan_ring_push(dev, (uint32_t)(d->shader_mc >> 40));

    vulcan_ring_push(dev, VULCAN_PACKET3_COMPUTE(VULCAN_PKT3_SET_SH_REG, 2));
    vulcan_ring_push(dev, VULCAN_mmCOMPUTE_PGM_RSRC1 - VULCAN_SH_REG_START);
    vulcan_ring_push(dev, rsrc1);
    vulcan_ring_push(dev, rsrc2);

    // User SGPR arguments
    if (d->user_data_count > 0) {
        vulcan_ring_push(dev, VULCAN_PACKET3_COMPUTE(VULCAN_PKT3_SET_SH_REG, d->user_data_count));
        vulcan_ring_push(dev, VULCAN_mmCOMPUTE_USER_DATA_0 - VULCAN_SH_REG_START);
        for (uint32_t i = 0; i < d->user_data_count; i++) {
            vulcan_ring_push(dev, d->user_data[i]);
        }
    }

    // Dispatch direct (COMPUTE_SHADER_EN | FORCE_START_AT_000 = 0x5)
    vulcan_ring_push(dev, VULCAN_PACKET3_COMPUTE(VULCAN_PKT3_DISPATCH_DIRECT, 3));
    vulcan_ring_push(dev, gx);
    vulcan_ring_push(dev, gy);
    vulcan_ring_push(dev, gz);
    vulcan_ring_push(dev, 5u);
    return 0;
}

static inline int vulcan_submit_and_wait(VulcanDevice *dev, double timeout_sec) {
    vulcan_barrier(dev);

    volatile uint32_t *fence_ptr = (volatile uint32_t *)(dev->host_ptr + VULCAN_HOST_FENCE_OFF);
    uint64_t fence_va = VULCAN_HOST_GART_VA + VULCAN_HOST_FENCE_OFF;
    uint32_t seq = ++dev->fence_seq;
    *fence_ptr = 0;

    vulcan_ring_push(dev, VULCAN_PACKET3(VULCAN_PKT3_WRITE_DATA, 3));
    vulcan_ring_push(dev, (5u << 8) | (1u << 20));
    vulcan_ring_push(dev, (uint32_t)fence_va);
    vulcan_ring_push(dev, (uint32_t)(fence_va >> 32));
    vulcan_ring_push(dev, seq);

    while ((dev->cp_wptr & 7u) != 0) {
        vulcan_ring_push(dev, VULCAN_PACKET3_NOP_1DW);
    }

    __sync_synchronize();
    (void)vulcan_wr32(dev, VULCAN_REG_CP_RB0_WPTR, dev->cp_wptr);
    dev->pending_dwords = 0;

    double t0 = vulcan_now_sec();
    while (*fence_ptr != seq) {
        if (vulcan_now_sec() - t0 > timeout_sec) {
            fprintf(stderr, "[vulcan] compute fence timeout (expected=0x%x got=0x%x grbm=0x%08x fault=0x%08x)\n",
                    seq, *fence_ptr,
                    vulcan_rr32(dev, VULCAN_REG_GRBM_STATUS),
                    vulcan_rr32(dev, VULCAN_REG_VM_CTX0_FAULT_STATUS));
            return -1;
        }
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif // VULCAN_H
