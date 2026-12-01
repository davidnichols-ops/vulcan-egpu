// atom-cmd.c — Run an arbitrary VBIOS ATOM command table (dry-run or live)
// e.g. SetEngineClock (0x0b) or SetMemoryClock (0x0c) with a 10 kHz clock argument.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <unistd.h>
#include <IOKit/IOKitLib.h>
#include "vulcan-env.h"

static void atom_delay_us(unsigned int us) { if (us) usleep(us); }
#define IOLog printf
#define IOMalloc(s) malloc(s)
#define IOFree(p, s) free(p)
#define IODelay(us) atom_delay_us(us)
#define IOSleep(ms) atom_delay_us((ms) * 1000)
#define ATOM_USERSPACE_TRACE
#include "../kext/atom-interpreter.c"

static io_connect_t g_conn;
static int g_dry;
static int g_ops;

static int open_gpu(void) {
    io_iterator_t iter;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUserService"), &iter) != KERN_SUCCESS) return 0;
    io_service_t svc = 0, cand;
    while ((cand = IOIteratorNext(iter))) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(cand, CFSTR("CFBundleIdentifier"), kCFAllocatorDefault, 0);
        int match = vulcan_env_match_dext(v);
        if (v) CFRelease(v);
        if (match) { svc = cand; break; }
        IOObjectRelease(cand);
    }
    IOObjectRelease(iter);
    if (!svc) return 0;
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &g_conn);
    IOObjectRelease(svc);
    return kr == KERN_SUCCESS;
}

static void reg_w(void *vctx, uint32_t reg, uint32_t val) {
    (void)vctx;
    uint32_t byte = reg * 4u;
    if (g_dry) {
        if (g_ops < 80) printf("  [DRY W] 0x%06x <= 0x%08x\n", byte, val);
        g_ops++;
        return;
    }
    uint64_t in[2] = { byte, val }; uint32_t oc = 0;
    IOConnectCallScalarMethod(g_conn, 12, in, 2, NULL, &oc);
    g_ops++;
}

static uint32_t reg_r(void *vctx, uint32_t reg) {
    (void)vctx;
    uint32_t byte = reg * 4u;
    if (g_dry) {
        if (g_ops < 80) printf("  [DRY R] 0x%06x\n", byte);
        g_ops++;
        return 0;
    }
    uint64_t in = byte, out = 0; uint32_t oc = 1;
    IOConnectCallScalarMethod(g_conn, 4, &in, 1, &out, &oc);
    g_ops++;
    return (uint32_t)out;
}

static void noop_w(void *c, uint32_t r, uint32_t v) { (void)c; (void)r; (void)v; }
static uint32_t noop_r(void *c, uint32_t r) { (void)c; (void)r; return 0; }

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <dry:0|1> <cmd_idx_hex> <param0> [param1]\n", argv[0]);
        return 1;
    }
    g_dry = atoi(argv[1]);
    int cmd_idx = (int)strtoul(argv[2], NULL, 0);
    uint32_t params[16] = {0};
    params[0] = (uint32_t)strtoul(argv[3], NULL, 0);
    if (argc > 4) params[1] = (uint32_t)strtoul(argv[4], NULL, 0);

    char default_bios[PATH_MAX];
    const char *bios_path = vulcan_env_path(default_bios, sizeof(default_bios), "amd-bridge/vbios-live.bin");
    FILE *f = fopen(bios_path, "rb");
    if (!f) { perror(bios_path); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *bios = malloc((size_t)sz);
    if (fread(bios, 1, (size_t)sz, f) != (size_t)sz) return 1;
    fclose(f);

    if (!g_dry && !open_gpu()) { fprintf(stderr, "open_gpu failed\n"); return 1; }

    atom_card_info card = { reg_w, reg_r, noop_w, noop_r, noop_w, noop_r };
    atom_context *ctx = atom_parse(&card, NULL, bios, (uint32_t)sz);
    atom_set_dry_run(ctx, g_dry);
    ctx->data_block = 0; ctx->reg_block = 0; ctx->fb_base = 0;
    ctx->io_mode = ATOM_IO_MM; ctx->execute_depth = 0; ctx->aborted = 0;

    int r = atom_execute_table_locked(ctx, cmd_idx, params, 16);
    printf("ATOM cmd 0x%02x (param0=%u, dry=%d): r=%d aborted=%d ops=%d\n",
           cmd_idx, params[0], g_dry, r, ctx->aborted, g_ops);
    atom_destroy(ctx);
    free(bios);
    return r ? 1 : 0;
}
