// atom-hw.c — execute the Polaris VBIOS ATOM ASIC_Init table against the DEXT.
// Register accesses go through VulcanAMDBridge; writes are batched but always
// flushed before reads or delays so bytecode ordering/timing is preserved.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <unistd.h>
#include <time.h>
#include <IOKit/IOKitLib.h>
#include "vulcan-env.h"

static void atom_hw_delay_us(unsigned int us);
#define IOLog printf
#define IOMalloc(s) malloc(s)
#define IOFree(p, s) free(p)
#define IODelay(us) atom_hw_delay_us(us)
#define IOSleep(ms) atom_hw_delay_us((ms) * 1000)

#define ATOM_USERSPACE_TRACE
#include "../kext/atom-interpreter.c"

#define HOST "/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge"
#define MAX_PENDING 4096

static io_connect_t hw_connect;
static int hw_use_iokit;
static int hw_fatal_error;
static atom_context *hw_atom_ctx;

static int hw_connect_open(void) {
    io_iterator_t iter;
    io_service_t service = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUserService"), &iter) != KERN_SUCCESS)
        return 0;
    io_service_t cand;
    while ((cand = IOIteratorNext(iter))) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(cand, CFSTR("CFBundleIdentifier"), kCFAllocatorDefault, 0);
        int match = vulcan_env_match_dext(v);
        if (v) CFRelease(v);
        if (match) { service = cand; break; }
        IOObjectRelease(cand);
    }
    IOObjectRelease(iter);
    if (!service) return 0;
    kern_return_t kr = IOServiceOpen(service, mach_task_self(), 0, &hw_connect);
    IOObjectRelease(service);
    if (kr != KERN_SUCCESS) return 0;
    hw_use_iokit = 1;
    return 1;
}

static uint32_t hw_read32_direct(uint32_t byte) {
    uint64_t input=byte, output=0;
    uint32_t outputCount=1;
    kern_return_t kr=IOConnectCallScalarMethod(hw_connect,4,&input,1,&output,&outputCount);
    if (kr!=KERN_SUCCESS || !outputCount) { hw_fatal_error=kr ? (int)kr : -1; if (hw_atom_ctx) hw_atom_ctx->aborted=1; return 0xffffffff; }
    return (uint32_t)output;
}

static int hw_write32_direct(uint32_t byte, uint32_t val) {
    uint64_t inputs[2]={byte,val};
    uint64_t output=0; uint32_t outputCount=0;
    kern_return_t kr=IOConnectCallScalarMethod(hw_connect,12,inputs,2,&output,&outputCount);
    if (kr!=KERN_SUCCESS) { hw_fatal_error=(int)kr; if (hw_atom_ctx) hw_atom_ctx->aborted=1; return -1; }
    return 0;
}

typedef struct { uint32_t reg, val; } pending_write;
static pending_write pending[MAX_PENDING];
static int pending_count;
static FILE *g_log_fp;
static unsigned long access_seq;

static void log_json_escape(const char *s) {
    if (!g_log_fp) return;
    for (const unsigned char *p=(const unsigned char *)s; *p; p++) {
        if (*p=='\\' || *p=='"') fprintf(g_log_fp,"\\%c",*p);
        else if (*p>=32 && *p<127) fputc(*p,g_log_fp);
        else fprintf(g_log_fp,"\\u%04x",*p);
    }
}

static int flush_writes(void) {
    if (!pending_count) return 0;
    char path[] = "/tmp/atom-hw-writes-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) { perror("mkstemp"); return -1; }
    FILE *f = fdopen(fd, "wb");
    if (!f) { close(fd); unlink(path); return -1; }
    fwrite("VSW1",1,4,f);
    uint32_t n=(uint32_t)pending_count;
    fwrite(&n,4,1,f);
    for (int i=0;i<pending_count;i++) {
        fwrite(&pending[i].reg,4,1,f);
        fwrite(&pending[i].val,4,1,f);
    }
    fclose(f);
    char cmd[1024];
    snprintf(cmd,sizeof(cmd),"%s streamregsraw %s >/tmp/atom-hw-stream.out 2>&1",HOST,path);
    int rc=system(cmd);
    if (g_log_fp) {
        for (int i=0;i<pending_count;i++) {
            fprintf(g_log_fp,"{\"seq\":%lu,\"op\":\"write\",\"reg\":\"0x%08x\",\"value\":\"0x%08x\"}\n",
                    access_seq++,pending[i].reg,pending[i].val);
        }
        fflush(g_log_fp);
    }
    unlink(path);
    if (rc != 0) {
        fprintf(stderr,"write flush failed rc=%d count=%d\n",rc,pending_count);
        pending_count=0;
        return -1;
    }
    pending_count=0;
    return 0;
}


static uint32_t fw_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void hw_log_write(uint32_t byte, uint32_t val) {
    if (g_log_fp) {
        fprintf(g_log_fp,"{\"seq\":%lu,\"op\":\"write\",\"reg\":\"0x%08x\",\"value\":\"0x%08x\"}\n",
                access_seq++,byte,val);
    }
}

static void hw_emit_injected_write(uint32_t byte, uint32_t val) {
    if (hw_use_iokit) {
        hw_write32_direct(byte,val);
    } else {
        if (pending_count >= MAX_PENDING) flush_writes();
        pending[pending_count++] = (pending_write){byte,val};
    }
    hw_log_write(byte,val);
}

/* Polaris ASIC_Init prepares the MC sequencer for a training program.  A
   full physical Polaris ROM normally carries that program behind the ROM
   controller, while this 64 KiB extracted ROM image cannot contain the
   documented 0x38000 MCU region.  Prefer the VBIOS-native ROM copy if the
   bytecode performs it; if execution reaches the sequencer wake command with
   no SUP_PGM writes at all, substitute the external Linux polaris10_mc.bin
   payload at the still-open PGM_WRITE point.  This is a minimal interposition:
   the VBIOS's own 5/1 wake/run sequence remains responsible for activation. */
static int mc_fw_stage;
static unsigned int mc_fw_pgm_writes;
static int inject_mc_firmware_at_control_write(uint32_t byte, uint32_t val) {
    if (getenv("ATOM_NO_MC_FW"))
        return 0;
    if (byte == 0x28c8 && val == 0x10 && mc_fw_stage == 0) {
        mc_fw_stage = 1;
        return 0;
    }
    if ((byte == 0x28cc || byte == 0x303a0) && mc_fw_stage) {
        mc_fw_pgm_writes++;
        return 0;
    }
    if (byte == 0x28c8 && val == 0x5 && mc_fw_stage == 1 && mc_fw_pgm_writes == 0) {
        char default_fw[PATH_MAX];
        const char *fwpath = getenv("ATOM_MC_FW");
        if (!fwpath) fwpath = vulcan_env_path(default_fw, sizeof(default_fw), "amd-bridge/firmware/amdgpu/polaris10_mc.bin");
        FILE *f = fopen(fwpath,"rb");
        if (!f) { perror("polaris10_mc.bin"); return -1; }
        fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
        uint8_t *fw=malloc(sz);
        if (!fw || fread(fw,1,sz,f)!=(size_t)sz) { fclose(f); free(fw); return -1; }
        fclose(f);
        uint32_t ucode_bytes=fw_le32(fw+0x14), ucode_off=fw_le32(fw+0x18);
        if ((uint64_t)ucode_off+ucode_bytes>(uint64_t)sz) {
            fprintf(stderr,"bad MC firmware layout\n"); free(fw); return -1;
        }
        flush_writes();
        for (uint32_t off=0;off<ucode_bytes;off+=4)
            hw_emit_injected_write(0x28cc,fw_le32(fw+ucode_off+off));
        flush_writes();
        if (g_log_fp) { fprintf(g_log_fp,"{\"seq\":%lu,\"op\":\"mc_fw_ucode_fallback\",\"dwords\":%u}\n",access_seq++,ucode_bytes/4); fflush(g_log_fp); }
        fprintf(stderr,"ATOM: no ROM SUP_PGM stream observed; injected polaris10_mc.bin (%u dwords) before VBIOS wake\n",ucode_bytes/4);
        free(fw);
        mc_fw_stage = 2;
        return 0; /* let the original SUP_CNTL=5 wake the sequencer */
    }
    return 0;
}

static void atom_hw_delay_us(unsigned int us) {
    flush_writes();
    if (us) usleep(us);
}

static void hw_reg_write(void *vctx, uint32_t reg, uint32_t val) {
    (void)vctx;
    /* ATOM register operands are Linux-style dword indices; host uses byte offsets. */
    uint32_t byte = reg * 4u;
    int injected = inject_mc_firmware_at_control_write(byte,val);
    if (injected < 0) return;
    if (injected) return;
    if (hw_use_iokit) {
        hw_write32_direct(byte,val);
        if (g_log_fp) { fprintf(g_log_fp,"{\"seq\":%lu,\"op\":\"write\",\"reg\":\"0x%08x\",\"value\":\"0x%08x\"}\n",access_seq++,byte,val); }
    } else {
        if (pending_count >= MAX_PENDING) flush_writes();
        pending[pending_count++] = (pending_write){byte,val};
    }
}

static uint32_t hw_reg_read(void *vctx, uint32_t reg) {
    (void)vctx;
    flush_writes();
    uint32_t byte=reg * 4u;
    uint32_t val=0;
    int rc=0;
    if (hw_use_iokit) {
        val=hw_read32_direct(byte);
    } else {
        char cmd[512];
        snprintf(cmd,sizeof(cmd),"%s readreg 0x%x 2>/dev/null",HOST,byte);
        FILE *p=popen(cmd,"r");
        if (!p) return 0;
        char out[2048]={0};
        size_t nr=fread(out,1,sizeof(out)-1,p);
        (void)nr;
        rc=pclose(p);
        char *hex=strrchr(out,'x');
        if (hex) val=(uint32_t)strtoul(hex+1,NULL,16);
    }
    if (g_log_fp) {
        fprintf(g_log_fp,"{\"seq\":%lu,\"op\":\"read\",\"reg\":\"0x%08x\",\"value\":\"0x%08x\",\"rc\":%d}\n",
                access_seq++,byte,val,rc);
    }
    return val;
}

/* Linux leaves MC/PLL callback spaces unimplemented for Polaris; the VBIOS uses
   indirect MMIO/IIO sequences rather than these legacy operand classes. */
static void hw_mc_write(void *ctx, uint32_t reg, uint32_t val) { (void)ctx;(void)reg;(void)val; }
static uint32_t hw_mc_read(void *ctx, uint32_t reg) { (void)ctx;(void)reg; return 0; }
static void hw_pll_write(void *ctx, uint32_t reg, uint32_t val) { (void)ctx;(void)reg;(void)val; }
static uint32_t hw_pll_read(void *ctx, uint32_t reg) { (void)ctx;(void)reg; return 0; }

int main(int argc, char **argv) {
    char default_bios[PATH_MAX];
    const char *bios_path = argc>1 ? argv[1] : vulcan_env_path(default_bios, sizeof(default_bios), "amd-bridge/vbios.bin");
    const char *log_path = argc>2 ? argv[2] : "/tmp/atom-hw-log.jsonl";
    int dry = argc>3 && atoi(argv[3]);
    FILE *f=fopen(bios_path,"rb");
    if(!f){perror("fopen");return 1;}
    fseek(f,0,SEEK_END);long sz=ftell(f);fseek(f,0,SEEK_SET);
    uint8_t *bios=malloc(sz);
    if(!bios||fread(bios,1,sz,f)!=(size_t)sz){perror("read");return 1;}
    fclose(f);
    if(!dry) {
        g_log_fp=fopen(log_path,"w");
        if(!g_log_fp){perror("log");return 1;}
    }
    if(!dry) { int ok=hw_connect_open(); printf("ATOM direct user-client: %s\n", ok?"yes":"no"); if(getenv("ATOM_CONNTEST")) return ok?0:2; }
    atom_card_info card={hw_reg_write,hw_reg_read,hw_mc_write,hw_mc_read,hw_pll_write,hw_pll_read};
    atom_context *ctx=atom_parse(&card,NULL,bios,(uint32_t)sz);
    if(!ctx){fprintf(stderr,"atom_parse failed\n");return 1;}
    hw_atom_ctx=ctx;
    atom_set_dry_run(ctx,dry);
    int r=atom_asic_init(ctx);
    flush_writes();
    if(g_log_fp){fprintf(g_log_fp,"{\"seq\":%lu,\"op\":\"complete\",\"result\":%d,\"aborted\":%d}\n",access_seq++,r,ctx->aborted);fclose(g_log_fp);}
    if (hw_fatal_error) {
        fprintf(stderr,"ATOM hardware transport failed kr=0x%x; result is invalid\n",hw_fatal_error);
        r = -2;
    }
    printf("ATOM hardware result: %d aborted=%d log=%s\n",r,ctx->aborted,log_path);
    atom_destroy(ctx);
    free(bios);
    return r ? 1 : 0;
}
