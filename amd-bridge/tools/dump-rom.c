// dump-rom.c — dump the GPU's physical SPI VBIOS via SMC_IND_INDEX_0/DATA_0 (ROM_INDEX/ROM_DATA).
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <IOKit/IOKitLib.h>
#include <CoreFoundation/CoreFoundation.h>
#include "vulcan-env.h"

static io_connect_t conn;

static int open_gpu(void) {
    io_iterator_t iter;
    io_service_t service = 0, cand;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUserService"), &iter) != KERN_SUCCESS)
        return 0;
    while ((cand = IOIteratorNext(iter))) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(cand, CFSTR("CFBundleIdentifier"), kCFAllocatorDefault, 0);
        int match = vulcan_env_match_dext(v);
        if (v) CFRelease(v);
        if (match) { service = cand; break; }
        IOObjectRelease(cand);
    }
    IOObjectRelease(iter);
    if (!service) return 0;
    kern_return_t kr = IOServiceOpen(service, mach_task_self(), 0, &conn);
    IOObjectRelease(service);
    return kr == KERN_SUCCESS;
}

static uint32_t rr(uint32_t byte) {
    uint64_t in = byte, out = 0;
    uint32_t oc = 1;
    kern_return_t kr = IOConnectCallScalarMethod(conn, 4, &in, 1, &out, &oc);
    if (kr != KERN_SUCCESS || !oc) { fprintf(stderr, "read 0x%x failed kr=0x%x\n", byte, kr); exit(2); }
    return (uint32_t)out;
}

static void wr(uint32_t byte, uint32_t val) {
    uint64_t in[2] = { byte, val };
    uint64_t out = 0; uint32_t oc = 0;
    kern_return_t kr = IOConnectCallScalarMethod(conn, 12, in, 2, &out, &oc);
    if (kr != KERN_SUCCESS) { fprintf(stderr, "write 0x%x=0x%x failed kr=0x%x\n", byte, val, kr); exit(2); }
}

int main(int argc, char **argv) {
    char default_out[PATH_MAX];
    const char *out_path = argc > 1 ? argv[1] : vulcan_env_path(default_out, sizeof(default_out), "amd-bridge/vbios-live.bin");
    uint32_t size = argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 0) : 65536;
    if (!open_gpu()) { fprintf(stderr, "failed to open AMDRX580 user client\n"); return 1; }
    FILE *f = fopen(out_path, "wb");
    if (!f) { perror("fopen"); return 1; }
    wr(0x208, 0xc0600010);
    wr(0x20c, 0);
    wr(0x208, 0xc0600014);
    for (uint32_t off = 0; off < size; off += 4) {
        uint32_t v = rr(0x20c);
        fwrite(&v, 4, 1, f);
    }
    fclose(f);
    printf("dumped %u bytes to %s\n", size, out_path);
    return 0;
}
