//
// atom-test.c — Standalone userspace ATOM interpreter for debugging
// Reads vbios.bin and runs ASIC init in dry-run mode with instruction tracing
//

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

// Provide stubs for IOKit symbols so the kext source compiles standalone
#define IOLog printf
#define IOMalloc(s) malloc(s)
#define IOFree(p, s) free(p)
#define IODelay(us) usleep(us)
#define IOSleep(ms) usleep((ms) * 1000)
#include <stdbool.h>
#include <unistd.h>

// Include the interpreter source directly
#include "../kext/atom-interpreter.c"

// Stub card operations (dry-run, no hardware)
static void stub_reg_write(void *ctx, uint32_t reg, uint32_t val) {
    (void)ctx; (void)reg; (void)val;
}
static uint32_t stub_reg_read(void *ctx, uint32_t reg) {
    (void)ctx; (void)reg;
    return 0;
}
static void stub_mc_write(void *ctx, uint32_t reg, uint32_t val) {
    (void)ctx; (void)reg; (void)val;
}
static uint32_t stub_mc_read(void *ctx, uint32_t reg) {
    (void)ctx; (void)reg;
    return 0;
}
static void stub_pll_write(void *ctx, uint32_t reg, uint32_t val) {
    (void)ctx; (void)reg; (void)val;
}
static uint32_t stub_pll_read(void *ctx, uint32_t reg) {
    (void)ctx; (void)reg;
    return 0;
}

int main(int argc, char **argv) {
    const char *bios_path = (argc > 1) ? argv[1] : "vbios.bin";

    FILE *f = fopen(bios_path, "rb");
    if (!f) {
        perror("fopen");
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long bios_size = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *bios = malloc(bios_size);
    if (!bios) { fclose(f); return 1; }
    if (fread(bios, 1, bios_size, f) != (size_t)bios_size) {
        perror("fread");
        free(bios);
        fclose(f);
        return 1;
    }
    fclose(f);
    printf("Read %ld bytes from %s\n", bios_size, bios_path);

    atom_card_info card = {
        .reg_write = stub_reg_write,
        .reg_read = stub_reg_read,
        .mc_write = stub_mc_write,
        .mc_read = stub_mc_read,
        .pll_write = stub_pll_write,
        .pll_read = stub_pll_read,
    };

    atom_context *ctx = atom_parse(&card, NULL, bios, (uint32_t)bios_size);
    if (!ctx) {
        printf("atom_parse failed\n");
        free(bios);
        return 1;
    }

    atom_set_dry_run(ctx, 1);
    int r = atom_asic_init(ctx);
    printf("ATOM dry-run result: %d\n", r);

    atom_destroy(ctx);
    free(bios);
    return 0;
}
