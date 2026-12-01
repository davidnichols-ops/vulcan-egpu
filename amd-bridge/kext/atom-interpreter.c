//
// atom-interpreter.c — ATOM BIOS bytecode interpreter for AMD GPU initialization
//
// Ported from Linux drivers/gpu/drm/amd/amdgpu/atom.c
// Original author: Stanislaw Skowronek
// Licensed under MIT (dual-licensed with GPL)
//

#include <IOKit/IOLib.h>

// MARK: - ATOM constants

#define ATOM_BIOS_MAGIC      0xAA55
#define ATOM_ROM_MAGIC       0x4D4F5441  /* "ATOM" little-endian */
#define ATOM_ROM_HEADER_PTR  0x48        /* offset in BIOS to ATOM header pointer */
#define ATOM_ROM_MAGIC_PTR   4           /* offset in ATOM header to magic */
#define ATOM_ROM_CMD_PTR     0x1E        /* offset in ATOM header to cmd table ptr */
#define ATOM_ROM_DATA_PTR    0x20        /* offset in ATOM header to data table ptr */

#define ATOM_CMD_INIT        0

#define ATOM_CT_SIZE_PTR     0
#define ATOM_CT_WS_PTR       4
#define ATOM_CT_PS_PTR       5
#define ATOM_CT_PS_MASK      0x7F
#define ATOM_CT_CODE_PTR     6

#define ATOM_OP_CNT          127
#define ATOM_OP_EOT          91

#define ATOM_CASE_MAGIC      0x63
#define ATOM_CASE_END        0x5A5A

#define ATOM_ARG_REG         0
#define ATOM_ARG_PS          1
#define ATOM_ARG_WS          2
#define ATOM_ARG_FB          3
#define ATOM_ARG_ID          4
#define ATOM_ARG_IMM         5
#define ATOM_ARG_PLL         6
#define ATOM_ARG_MC          7

#define ATOM_SRC_DWORD       0
#define ATOM_SRC_WORD0       1
#define ATOM_SRC_WORD8       2
#define ATOM_SRC_WORD16      3
#define ATOM_SRC_BYTE0       4
#define ATOM_SRC_BYTE8       5
#define ATOM_SRC_BYTE16      6
#define ATOM_SRC_BYTE24      7

#define ATOM_WS_QUOTIENT     0x40
#define ATOM_WS_REMAINDER    0x41
#define ATOM_WS_DATAPTR      0x42
#define ATOM_WS_SHIFT        0x43
#define ATOM_WS_OR_MASK      0x44
#define ATOM_WS_AND_MASK     0x45
#define ATOM_WS_FB_WINDOW    0x46
#define ATOM_WS_ATTRIBUTES   0x47
#define ATOM_WS_REGPTR       0x48

#define ATOM_IIO_NOP         0
#define ATOM_IIO_START       1
#define ATOM_IIO_READ        2
#define ATOM_IIO_WRITE       3
#define ATOM_IIO_CLEAR       4
#define ATOM_IIO_SET         5
#define ATOM_IIO_MOVE_INDEX  6
#define ATOM_IIO_MOVE_ATTR   7
#define ATOM_IIO_MOVE_DATA   8
#define ATOM_IIO_END         9

#define ATOM_IO_MM           0
#define ATOM_IO_PCI          1
#define ATOM_IO_SYSIO        2
#define ATOM_IO_IIO          0x80

#define ATOM_PORT_ATI        0
#define ATOM_PORT_PCI        1
#define ATOM_PORT_SYSIO      2

#define ATOM_COND_ABOVE         0
#define ATOM_COND_ABOVEOREQUAL  1
#define ATOM_COND_ALWAYS        2
#define ATOM_COND_BELOW         3
#define ATOM_COND_BELOWOREQUAL  4
#define ATOM_COND_EQUAL         5
#define ATOM_COND_NOTEQUAL      6

#define ATOM_UNIT_MICROSEC      0
#define ATOM_UNIT_MILLISEC      1

#define ATOM_EXECUTE_MAX_DEPTH  32

// MARK: - BIOS access helpers (bounds-checked)

// Global bios_size for bounds checking in helpers
static uint32_t g_bios_size = 0;

static inline uint8_t bios_u8(const uint8_t *bios, int ptr) {
    if ((uint32_t)ptr >= g_bios_size) return 0;
    return bios[ptr];
}
static inline uint16_t bios_u16(const uint8_t *bios, int ptr) {
    if ((uint32_t)(ptr + 1) >= g_bios_size) return 0;
    return bios[ptr] | ((uint16_t)bios[ptr+1] << 8);
}
static inline uint32_t bios_u32(const uint8_t *bios, int ptr) {
    if ((uint32_t)(ptr + 3) >= g_bios_size) return 0;
    return bios_u16(bios, ptr) | ((uint32_t)bios_u16(bios, ptr+2) << 16);
}

// MARK: - Register access callbacks

typedef struct {
    void (*reg_write)(void *ctx, uint32_t reg, uint32_t val);
    uint32_t (*reg_read)(void *ctx, uint32_t reg);
    void (*mc_write)(void *ctx, uint32_t reg, uint32_t val);
    uint32_t (*mc_read)(void *ctx, uint32_t reg);
    void (*pll_write)(void *ctx, uint32_t reg, uint32_t val);
    uint32_t (*pll_read)(void *ctx, uint32_t reg);
} atom_card_info;

// MARK: - ATOM context

typedef struct {
    atom_card_info *card;
    void *card_ctx;
    const uint8_t *bios;
    uint32_t bios_size;
    uint32_t cmd_table, data_table;
    uint16_t iio[256];

    uint16_t data_block;
    uint32_t fb_base;
    uint32_t divmul[2];
    uint16_t io_attr;
    uint16_t reg_block;
    uint8_t shift;
    int cs_equal, cs_above;
    int io_mode;
    uint32_t scratch[5120]; /* 20 KiB, Linux default ATOM scratch */
    int scratch_size_bytes;

    unsigned int execute_depth;
    int dry_run;       /* if nonzero, suppress all MMIO writes */
    int aborted;       /* set on safety violation */
} atom_context;

// MARK: - Execution context

typedef struct {
    atom_context *ctx;
    uint32_t *ps;
    uint32_t ws[256];
    int ps_size, ws_size;
    int ps_shift;
    uint16_t start;
    unsigned last_jump;
    bool abort;
} atom_exec_context;

// MARK: - Tables

static uint32_t atom_arg_mask[8] = {
    0xFFFFFFFF, 0xFFFF, 0xFFFF00, 0xFFFF0000,
    0xFF, 0xFF00, 0xFF0000, 0xFF000000
};
static int atom_arg_shift[8] = { 0, 0, 8, 16, 0, 8, 16, 24 };

static int atom_dst_to_src[8][4] = {
    {0, 0, 0, 0},
    {1, 2, 3, 0},
    {1, 2, 3, 0},
    {1, 2, 3, 0},
    {4, 5, 6, 7},
    {4, 5, 6, 7},
    {4, 5, 6, 7},
    {4, 5, 6, 7},
};
static int atom_def_dst[8] = { 0, 0, 1, 2, 0, 1, 2, 3 };

// Forward declaration (needed for atom_op_calltable)
static int atom_execute_table_locked(atom_context *ctx, int index,
                                      uint32_t *params, int params_size);

// MARK: - IIO execution

static uint32_t atom_iio_execute(atom_context *ctx, int base,
                                  uint32_t index, uint32_t data)
{
    uint32_t temp = 0xCDCDCDCD;
    int start = base;
    int iterations = 0;
    int max_iter = 4096;

    while (base + 3 < (int)ctx->bios_size && iterations < max_iter) {
        iterations++;
        switch (bios_u8(ctx->bios, base)) {
        case ATOM_IIO_NOP:
            base++;
            break;
        case ATOM_IIO_READ:
            temp = ctx->dry_run ? 0 : ctx->card->reg_read(ctx->card_ctx, bios_u16(ctx->bios, base + 1));
            base += 3;
            break;
        case ATOM_IIO_WRITE:
            if (!ctx->dry_run)
                ctx->card->reg_write(ctx->card_ctx, bios_u16(ctx->bios, base + 1), temp);
            base += 3;
            break;
        case ATOM_IIO_CLEAR:
            temp &= ~((0xFFFFFFFF >> (32 - bios_u8(ctx->bios, base + 1)))
                       << bios_u8(ctx->bios, base + 2));
            base += 3;
            break;
        case ATOM_IIO_SET:
            temp |= (0xFFFFFFFF >> (32 - bios_u8(ctx->bios, base + 1)))
                     << bios_u8(ctx->bios, base + 2);
            base += 3;
            break;
        case ATOM_IIO_MOVE_INDEX:
            temp &= ~((0xFFFFFFFF >> (32 - bios_u8(ctx->bios, base + 1)))
                       << bios_u8(ctx->bios, base + 3));
            temp |= ((index >> bios_u8(ctx->bios, base + 2))
                     & (0xFFFFFFFF >> (32 - bios_u8(ctx->bios, base + 1))))
                     << bios_u8(ctx->bios, base + 3);
            base += 4;
            break;
        case ATOM_IIO_MOVE_DATA:
            temp &= ~((0xFFFFFFFF >> (32 - bios_u8(ctx->bios, base + 1)))
                       << bios_u8(ctx->bios, base + 3));
            temp |= ((data >> bios_u8(ctx->bios, base + 2))
                     & (0xFFFFFFFF >> (32 - bios_u8(ctx->bios, base + 1))))
                     << bios_u8(ctx->bios, base + 3);
            base += 4;
            break;
        case ATOM_IIO_MOVE_ATTR:
            temp &= ~((0xFFFFFFFF >> (32 - bios_u8(ctx->bios, base + 1)))
                       << bios_u8(ctx->bios, base + 3));
            temp |= ((ctx->io_attr >> bios_u8(ctx->bios, base + 2))
                     & (0xFFFFFFFF >> (32 - bios_u8(ctx->bios, base + 1))))
                     << bios_u8(ctx->bios, base + 3);
            base += 4;
            break;
        case ATOM_IIO_END:
            return temp;
        default:
            IOLog("ATOM: Unknown IIO opcode 0x%02X @%d\n",
                  bios_u8(ctx->bios, base), base);
            ctx->aborted = 1;
            return 0;
        }
    }
    if (iterations >= max_iter)
        IOLog("ATOM: IIO max iterations at offset %d\n", start);
    else
        IOLog("ATOM: IIO at offset %d runs past BIOS\n", start);
    ctx->aborted = 1;
    return 0;
}

// MARK: - Source operand fetch

static uint32_t atom_get_src_int(atom_exec_context *ctx, uint8_t attr,
                                  int *ptr, uint32_t *saved, int print)
{
    uint32_t idx, val = 0xCDCDCDCD, align, arg;
    atom_context *gctx = ctx->ctx;
    arg = attr & 7;
    align = (attr >> 3) & 7;

    switch (arg) {
    case ATOM_ARG_REG:
        idx = bios_u16(gctx->bios, *ptr);
        *ptr += 2;
        idx += gctx->reg_block;
        if (gctx->io_mode == ATOM_IO_MM) {
            if (gctx->dry_run)
                val = 0;
            else
                val = gctx->card->reg_read(gctx->card_ctx, idx);
        } else if (gctx->io_mode & 0x80) {
            if (gctx->iio[gctx->io_mode & 0x7F])
                val = atom_iio_execute(gctx, gctx->iio[gctx->io_mode & 0x7F], idx, 0);
        }
        break;
    case ATOM_ARG_PS:
        idx = bios_u8(gctx->bios, *ptr);
        (*ptr)++;
        if (idx < (unsigned)ctx->ps_size)
            val = ctx->ps[idx];
        break;
    case ATOM_ARG_WS:
        idx = bios_u8(gctx->bios, *ptr);
        (*ptr)++;
        switch (idx) {
        case ATOM_WS_QUOTIENT:  val = gctx->divmul[0]; break;
        case ATOM_WS_REMAINDER: val = gctx->divmul[1]; break;
        case ATOM_WS_DATAPTR:   val = gctx->data_block; break;
        case ATOM_WS_SHIFT:     val = gctx->shift; break;
        case ATOM_WS_OR_MASK:   val = 1 << gctx->shift; break;
        case ATOM_WS_AND_MASK:  val = ~(1 << gctx->shift); break;
        case ATOM_WS_FB_WINDOW: val = gctx->fb_base; break;
        case ATOM_WS_ATTRIBUTES: val = gctx->io_attr; break;
        case ATOM_WS_REGPTR:    val = gctx->reg_block; break;
        default:
            if (idx < (unsigned)ctx->ws_size)
                val = ctx->ws[idx];
            break;
        }
        break;
    case ATOM_ARG_ID:
        idx = bios_u16(gctx->bios, *ptr);
        *ptr += 2;
        val = bios_u32(gctx->bios, idx + gctx->data_block);
        break;
    case ATOM_ARG_FB:
        idx = bios_u8(gctx->bios, *ptr);
        (*ptr)++;
        {
            uint32_t fb_idx = (gctx->fb_base / 4) + idx;
            if ((gctx->fb_base + (idx * 4)) <= (uint32_t)gctx->scratch_size_bytes)
                val = gctx->scratch[fb_idx];
            else {
                IOLog("ATOM: FB access out of bounds fb_base=0x%X idx=%d size=%d\n",
                      gctx->fb_base, idx, gctx->scratch_size_bytes);
                gctx->aborted = 1;
                val = 0;
            }
        }
        break;
    case ATOM_ARG_IMM:
        switch (align) {
        case ATOM_SRC_DWORD:
            val = bios_u32(gctx->bios, *ptr);
            *ptr += 4;
            break;
        case ATOM_SRC_WORD0:
        case ATOM_SRC_WORD8:
        case ATOM_SRC_WORD16:
            val = bios_u16(gctx->bios, *ptr);
            *ptr += 2;
            break;
        default:
            val = bios_u8(gctx->bios, *ptr);
            (*ptr)++;
            break;
        }
        if (saved) *saved = val;
        return val;
    case ATOM_ARG_PLL:
        idx = bios_u8(gctx->bios, *ptr);
        (*ptr)++;
        val = gctx->dry_run ? 0 : gctx->card->pll_read(gctx->card_ctx, idx);
        break;
    case ATOM_ARG_MC:
        idx = bios_u8(gctx->bios, *ptr);
        (*ptr)++;
        val = gctx->dry_run ? 0 : gctx->card->mc_read(gctx->card_ctx, idx);
        break;
    }

    if (saved) *saved = val;
    val &= atom_arg_mask[align];
    val >>= atom_arg_shift[align];
    return val;
}

static uint32_t atom_get_src(atom_exec_context *ctx, uint8_t attr, int *ptr)
{
    return atom_get_src_int(ctx, attr, ptr, NULL, 0);
}

/* Direct src read — no alignment mask/shift applied (used by atom_op_mask) */
static uint32_t atom_get_src_direct(atom_exec_context *ctx, uint32_t align, int *ptr)
{
    uint8_t attr = (align << 3) | ATOM_ARG_IMM;
    uint32_t val;
    switch (align) {
    case ATOM_SRC_DWORD:
        val = bios_u32(ctx->ctx->bios, *ptr);
        *ptr += 4;
        break;
    case ATOM_SRC_WORD0:
    case ATOM_SRC_WORD8:
    case ATOM_SRC_WORD16:
        val = bios_u16(ctx->ctx->bios, *ptr);
        *ptr += 2;
        break;
    default:
        val = bios_u8(ctx->ctx->bios, *ptr);
        (*ptr)++;
        break;
    }
    return val;
}

static void atom_skip_src_int(atom_exec_context *ctx, uint8_t attr, int *ptr)
{
    uint32_t align = (attr >> 3) & 7, arg = attr & 7;
    switch (arg) {
    case ATOM_ARG_REG:
    case ATOM_ARG_ID:
        *ptr += 2;
        break;
    case ATOM_ARG_PLL:
    case ATOM_ARG_MC:
    case ATOM_ARG_PS:
    case ATOM_ARG_WS:
    case ATOM_ARG_FB:
        (*ptr)++;
        break;
    case ATOM_ARG_IMM:
        switch (align) {
        case ATOM_SRC_DWORD: *ptr += 4; return;
        case ATOM_SRC_WORD0:
        case ATOM_SRC_WORD8:
        case ATOM_SRC_WORD16: *ptr += 2; return;
        default: (*ptr)++; return;
        }
        break;
    }
}

// MARK: - Destination operand

static uint32_t atom_get_dst(atom_exec_context *ctx, int arg, uint8_t attr,
                              int *ptr, uint32_t *saved, int print)
{
    // arg provides the low 3 bits (destination type)
    // attr provides alignment info via dst_to_src mapping
    return atom_get_src_int(ctx,
                            arg | (atom_dst_to_src[(attr >> 3) & 7][(attr >> 6) & 3] << 3),
                            ptr, saved, print);
}

static void atom_skip_dst(atom_exec_context *ctx, int arg, uint8_t attr, int *ptr)
{
    atom_skip_src_int(ctx,
                      arg | (atom_dst_to_src[(attr >> 3) & 7][(attr >> 6) & 3] << 3),
                      ptr);
}

static void atom_put_dst(atom_exec_context *ctx, int arg, uint8_t attr,
                         int *ptr, uint32_t val, uint32_t saved)
{
    uint32_t align = atom_dst_to_src[(attr >> 3) & 7][(attr >> 6) & 3];
    uint32_t idx;
    atom_context *gctx = ctx->ctx;

    val <<= atom_arg_shift[align];
    val &= atom_arg_mask[align];
    saved &= ~atom_arg_mask[align];
    val |= saved;

    switch (arg) {
    case ATOM_ARG_REG:
        idx = bios_u16(gctx->bios, *ptr);
        *ptr += 2;
        idx += gctx->reg_block;
        if (gctx->io_mode == ATOM_IO_MM) {
            if (!gctx->dry_run) {
                if (idx == 0)
                    gctx->card->reg_write(gctx->card_ctx, idx, val << 2);
                else
                    gctx->card->reg_write(gctx->card_ctx, idx, val);
            }
        } else if (gctx->io_mode & 0x80) {
            if (gctx->iio[gctx->io_mode & 0xFF])
                atom_iio_execute(gctx, gctx->iio[gctx->io_mode & 0xFF], idx, val);
        }
        break;
    case ATOM_ARG_PS:
        idx = bios_u8(gctx->bios, *ptr);
        (*ptr)++;
        if (idx < (unsigned)ctx->ps_size)
            ctx->ps[idx] = val;
        break;
    case ATOM_ARG_WS:
        idx = bios_u8(gctx->bios, *ptr);
        (*ptr)++;
        switch (idx) {
        case ATOM_WS_QUOTIENT:  gctx->divmul[0] = val; break;
        case ATOM_WS_REMAINDER: gctx->divmul[1] = val; break;
        case ATOM_WS_DATAPTR:   gctx->data_block = val; break;
        case ATOM_WS_SHIFT:     gctx->shift = val; break;
        case ATOM_WS_OR_MASK:
        case ATOM_WS_AND_MASK:
            break;
        case ATOM_WS_FB_WINDOW: gctx->fb_base = val; break;
        case ATOM_WS_ATTRIBUTES: gctx->io_attr = val; break;
        case ATOM_WS_REGPTR:    gctx->reg_block = val; break;
        default:
            if (idx < (unsigned)ctx->ws_size)
                ctx->ws[idx] = val;
            break;
        }
        break;
    case ATOM_ARG_FB:
        idx = bios_u8(gctx->bios, *ptr);
        (*ptr)++;
        {
            uint32_t fb_idx = (gctx->fb_base / 4) + idx;
            if ((gctx->fb_base + (idx * 4)) <= (uint32_t)gctx->scratch_size_bytes)
                gctx->scratch[fb_idx] = val;
            else {
                IOLog("ATOM: FB write out of bounds fb_base=0x%X idx=%d size=%d\n",
                      gctx->fb_base, idx, gctx->scratch_size_bytes);
                gctx->aborted = 1;
            }
        }
        break;
    case ATOM_ARG_PLL:
        idx = bios_u8(gctx->bios, *ptr);
        (*ptr)++;
        if (!gctx->dry_run)
            gctx->card->pll_write(gctx->card_ctx, idx, val);
        break;
    case ATOM_ARG_MC:
        idx = bios_u8(gctx->bios, *ptr);
        (*ptr)++;
        if (!gctx->dry_run)
            gctx->card->mc_write(gctx->card_ctx, idx, val);
        break;
    case ATOM_ARG_ID:
        IOLog("ATOM: ID is read-only\n");
        *ptr += 2;
        break;
    }
}

// MARK: - Opcodes

static void atom_op_move(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t src, saved;
    int dptr = *ptr;
    if (((attr >> 3) & 7) != ATOM_SRC_DWORD) {
        atom_get_dst(ctx, arg, attr, ptr, &saved, 0);
    } else {
        atom_skip_dst(ctx, arg, attr, ptr);
        saved = 0xCDCDCDCD;
    }
    src = atom_get_src(ctx, attr, ptr);
    atom_put_dst(ctx, arg, attr, &dptr, src, saved);
}

static void atom_op_and(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, src, saved;
    int dptr = *ptr;
    dst = atom_get_dst(ctx, arg, attr, ptr, &saved, 0);
    src = atom_get_src(ctx, attr, ptr);
    dst &= src;
    atom_put_dst(ctx, arg, attr, &dptr, dst, saved);
}

static void atom_op_or(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, src, saved;
    int dptr = *ptr;
    dst = atom_get_dst(ctx, arg, attr, ptr, &saved, 0);
    src = atom_get_src(ctx, attr, ptr);
    dst |= src;
    atom_put_dst(ctx, arg, attr, &dptr, dst, saved);
}

static void atom_op_xor(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, src, saved;
    int dptr = *ptr;
    dst = atom_get_dst(ctx, arg, attr, ptr, &saved, 0);
    src = atom_get_src(ctx, attr, ptr);
    dst ^= src;
    atom_put_dst(ctx, arg, attr, &dptr, dst, saved);
}

static void atom_op_add(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, src, saved;
    int dptr = *ptr;
    dst = atom_get_dst(ctx, arg, attr, ptr, &saved, 0);
    src = atom_get_src(ctx, attr, ptr);
    dst += src;
    atom_put_dst(ctx, arg, attr, &dptr, dst, saved);
}

static void atom_op_sub(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, src, saved;
    int dptr = *ptr;
    dst = atom_get_dst(ctx, arg, attr, ptr, &saved, 0);
    src = atom_get_src(ctx, attr, ptr);
    dst -= src;
    atom_put_dst(ctx, arg, attr, &dptr, dst, saved);
}

static void atom_op_shift_left(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, shift, saved;
    int dptr = *ptr;
    attr &= 0x38;
    attr |= atom_def_dst[attr >> 3] << 6;
    dst = atom_get_dst(ctx, arg, attr, ptr, &saved, 1);
    shift = atom_get_src_direct(ctx, ATOM_SRC_BYTE0, ptr);
    dst <<= shift;
    atom_put_dst(ctx, arg, attr, &dptr, dst, saved);
}

static void atom_op_shift_right(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, shift, saved;
    int dptr = *ptr;
    attr &= 0x38;
    attr |= atom_def_dst[attr >> 3] << 6;
    dst = atom_get_dst(ctx, arg, attr, ptr, &saved, 1);
    shift = atom_get_src_direct(ctx, ATOM_SRC_BYTE0, ptr);
    dst >>= shift;
    atom_put_dst(ctx, arg, attr, &dptr, dst, saved);
}

static void atom_op_shl(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, shift, saved;
    int dptr = *ptr;
    uint32_t dst_align = atom_dst_to_src[(attr >> 3) & 7][(attr >> 6) & 3];
    dst = atom_get_dst(ctx, arg, attr, ptr, &saved, 1);
    dst = saved;
    shift = atom_get_src(ctx, attr, ptr);
    dst <<= shift;
    dst &= atom_arg_mask[dst_align];
    dst >>= atom_arg_shift[dst_align];
    atom_put_dst(ctx, arg, attr, &dptr, dst, saved);
}

static void atom_op_shr(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, shift, saved;
    int dptr = *ptr;
    uint32_t dst_align = atom_dst_to_src[(attr >> 3) & 7][(attr >> 6) & 3];
    dst = atom_get_dst(ctx, arg, attr, ptr, &saved, 1);
    dst = saved;
    shift = atom_get_src(ctx, attr, ptr);
    dst >>= shift;
    dst &= atom_arg_mask[dst_align];
    dst >>= atom_arg_shift[dst_align];
    atom_put_dst(ctx, arg, attr, &dptr, dst, saved);
}

static void atom_op_mul(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, src;
    dst = atom_get_dst(ctx, arg, attr, ptr, NULL, 0);
    src = atom_get_src(ctx, attr, ptr);
    /* Linux: ctx->ctx->divmul[0] = dst * src; (32-bit) */
    ctx->ctx->divmul[0] = dst * src;
}

static void atom_op_div(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, src;
    dst = atom_get_dst(ctx, arg, attr, ptr, NULL, 0);
    src = atom_get_src(ctx, attr, ptr);
    if (src == 0) {
        ctx->ctx->divmul[0] = 0;
        ctx->ctx->divmul[1] = 0;
    } else {
        ctx->ctx->divmul[0] = dst / src;
        ctx->ctx->divmul[1] = dst % src;
    }
}

static void atom_op_mul32(atom_exec_context *ctx, int *ptr, int arg)
{
    uint64_t val64;
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, src;
    dst = atom_get_dst(ctx, arg, attr, ptr, NULL, 1);
    src = atom_get_src(ctx, attr, ptr);
    val64 = (uint64_t)dst * (uint64_t)src;
    ctx->ctx->divmul[0] = (uint32_t)val64;
    ctx->ctx->divmul[1] = (uint32_t)(val64 >> 32);
}

static void atom_op_div32(atom_exec_context *ctx, int *ptr, int arg)
{
    uint64_t val64;
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, src;
    dst = atom_get_dst(ctx, arg, attr, ptr, NULL, 1);
    src = atom_get_src(ctx, attr, ptr);
    if (src != 0) {
        val64 = dst;
        val64 |= ((uint64_t)ctx->ctx->divmul[1]) << 32;
        val64 /= src;
        ctx->ctx->divmul[0] = (uint32_t)val64;
        ctx->ctx->divmul[1] = (uint32_t)(val64 >> 32);
    } else {
        ctx->ctx->divmul[0] = 0;
        ctx->ctx->divmul[1] = 0;
    }
}

static void atom_op_mask(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, mask, src, saved;
    int dptr = *ptr;
    dst = atom_get_dst(ctx, arg, attr, ptr, &saved, 0);
    mask = atom_get_src_direct(ctx, (attr >> 3) & 7, ptr);
    src = atom_get_src(ctx, attr, ptr);
    dst &= mask;
    dst |= src;
    atom_put_dst(ctx, arg, attr, &dptr, dst, saved);
}

static void atom_op_clear(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t saved;
    int dptr = *ptr;
    attr &= 0x38;
    attr |= atom_def_dst[attr >> 3] << 6;
    atom_get_dst(ctx, arg, attr, ptr, &saved, 0);
    atom_put_dst(ctx, arg, attr, &dptr, 0, saved);
}

static void atom_op_setdatablock(atom_exec_context *ctx, int *ptr, int arg)
{
    /* Linux: idx = U8(*ptr); (*ptr)++; lookup in data_table */
    int idx = bios_u8(ctx->ctx->bios, *ptr);
    (*ptr)++;
    if (idx == 0)
        ctx->ctx->data_block = 0;
    else if (idx == 255)
        ctx->ctx->data_block = ctx->start;
    else {
        uint32_t off = ctx->ctx->data_table + 4 + 2 * idx;
        if (off + 1 < ctx->ctx->bios_size)
            ctx->ctx->data_block = bios_u16(ctx->ctx->bios, off);
        else {
            IOLog("ATOM: setdatablock idx=%d out of BIOS\n", idx);
            ctx->ctx->aborted = 1;
        }
    }
}

static void atom_op_setregblock(atom_exec_context *ctx, int *ptr, int arg)
{
    /* Linux: ctx->ctx->reg_block = U16(*ptr); (*ptr) += 2; */
    ctx->ctx->reg_block = bios_u16(ctx->ctx->bios, *ptr);
    *ptr += 2;
    /* Only log non-zero regblock changes to reduce noise */
    if (ctx->ctx->reg_block)
        IOLog("ATOM: setregblock = 0x%X\n", ctx->ctx->reg_block);
}

static void atom_op_setfbbase(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t val = atom_get_src(ctx, attr, ptr);
    ctx->ctx->fb_base = val;
    IOLog("ATOM: setfbbase = 0x%X\n", val);
}

static void atom_op_setport(atom_exec_context *ctx, int *ptr, int arg)
{
    uint32_t val;
    switch (arg) {
    case ATOM_PORT_ATI:
        val = bios_u16(ctx->ctx->bios, *ptr);
        *ptr += 2;
        if (val == 0)
            ctx->ctx->io_mode = ATOM_IO_MM;
        else
            ctx->ctx->io_mode = ATOM_IO_IIO | val;
        break;
    case ATOM_PORT_PCI:
        val = bios_u8(ctx->ctx->bios, *ptr);
        (*ptr)++;
        ctx->ctx->io_mode = ATOM_IO_PCI;
        break;
    case ATOM_PORT_SYSIO:
        val = bios_u8(ctx->ctx->bios, *ptr);
        (*ptr)++;
        ctx->ctx->io_mode = ATOM_IO_SYSIO;
        break;
    }
}

static void atom_op_delay(atom_exec_context *ctx, int *ptr, int arg)
{
    uint32_t count = bios_u8(ctx->ctx->bios, (*ptr)++);
    if (arg == ATOM_UNIT_MICROSEC)
        IODelay(count);
    else
        IOSleep(count);
}

static void atom_op_calltable(atom_exec_context *ctx, int *ptr, int arg)
{
    int idx = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint16_t table_list_size = bios_u16(ctx->ctx->bios, ctx->ctx->cmd_table + ATOM_CT_SIZE_PTR);

    /* Validate index against table list size */
    if (idx >= table_list_size / 2) {
        IOLog("ATOM: calltable index %d out of range (list=%d)\n",
              idx, table_list_size / 2);
        ctx->ctx->aborted = 1;
        ctx->abort = true;
        return;
    }

    /* Validate the table offset pointer read is within BIOS */
    uint32_t off_ptr = ctx->ctx->cmd_table + 4 + 2 * idx;
    if (off_ptr + 1 >= ctx->ctx->bios_size) {
        IOLog("ATOM: calltable offset ptr %d past BIOS\n", off_ptr);
        ctx->ctx->aborted = 1;
        ctx->abort = true;
        return;
    }

    if (bios_u16(ctx->ctx->bios, off_ptr)) {
        if (ctx->ctx->execute_depth >= ATOM_EXECUTE_MAX_DEPTH) {
            IOLog("ATOM: Max recursion depth at table %d\n", idx);
            ctx->abort = true;
            return;
        }
        ctx->ctx->execute_depth++;
        int r = atom_execute_table_locked(ctx->ctx, idx,
                                          ctx->ps + ctx->ps_shift,
                                          ctx->ps_size - ctx->ps_shift);
        ctx->ctx->execute_depth--;
        if (r) ctx->abort = true;
    }
}

static void atom_op_repeat(atom_exec_context *ctx, int *ptr, int arg)
{
    /* Linux: no operands, just logs "unimplemented" */
    IOLog("ATOM: repeat (unimplemented)\n");
}

static void atom_op_nop(atom_exec_context *ctx, int *ptr, int arg) {}

static void atom_op_eot(atom_exec_context *ctx, int *ptr, int arg)
{
    ctx->abort = true;
}

static void atom_op_jump(atom_exec_context *ctx, int *ptr, int arg)
{
    /* Linux: target = U16(*ptr); (*ptr) += 2; — no attr byte */
    uint32_t target = bios_u16(ctx->ctx->bios, *ptr);
    *ptr += 2;
    bool do_jump = false;
    switch (arg) {
    case ATOM_COND_ALWAYS: do_jump = true; break;
    case ATOM_COND_EQUAL: do_jump = ctx->ctx->cs_equal; break;
    case ATOM_COND_NOTEQUAL: do_jump = !ctx->ctx->cs_equal; break;
    case ATOM_COND_ABOVE: do_jump = ctx->ctx->cs_above; break;
    case ATOM_COND_BELOW: do_jump = !ctx->ctx->cs_above && !ctx->ctx->cs_equal; break;
    case ATOM_COND_ABOVEOREQUAL: do_jump = ctx->ctx->cs_above || ctx->ctx->cs_equal; break;
    case ATOM_COND_BELOWOREQUAL: do_jump = !ctx->ctx->cs_above; break;
    }
    if (do_jump) {
        int jump_target = target + ctx->start;
        if (jump_target < 0 || jump_target >= (int)ctx->ctx->bios_size) {
            IOLog("ATOM: Jump target %d out of BIOS (target=%d start=%d)\n",
                  jump_target, target, ctx->start);
            ctx->ctx->aborted = 1;
            ctx->abort = true;
            return;
        }
        *ptr = jump_target;
        ctx->last_jump = target;
    }
}

static void atom_op_compare(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, src;
    dst = atom_get_dst(ctx, arg, attr, ptr, NULL, 0);
    src = atom_get_src(ctx, attr, ptr);
    ctx->ctx->cs_equal = (dst == src);
    ctx->ctx->cs_above = (dst > src);
}

static void atom_op_test(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t dst, src;
    dst = atom_get_dst(ctx, arg, attr, ptr, NULL, 0);
    src = atom_get_src(ctx, attr, ptr);
    ctx->ctx->cs_equal = ((dst & src) == 0);
}

static void atom_op_switch(atom_exec_context *ctx, int *ptr, int arg)
{
    /* Matches Linux kernel: case values read via atom_get_src with
     * (attr & 0x38) | ATOM_ARG_IMM, respecting alignment field */
    uint8_t attr = bios_u8(ctx->ctx->bios, (*ptr)++);
    uint32_t src, val, target;
    src = atom_get_src(ctx, attr, ptr);
    while (bios_u16(ctx->ctx->bios, *ptr) != ATOM_CASE_END) {
        if (bios_u8(ctx->ctx->bios, *ptr) == ATOM_CASE_MAGIC) {
            (*ptr)++;
            val = atom_get_src(ctx, (attr & 0x38) | ATOM_ARG_IMM, ptr);
            target = bios_u16(ctx->ctx->bios, *ptr);
            if (val == src) {
                int jump = target + ctx->start;
                if (jump < 0 || jump >= (int)ctx->ctx->bios_size) {
                    IOLog("ATOM: Switch target %d out of BIOS\n", jump);
                    ctx->ctx->aborted = 1;
                    ctx->abort = true;
                    return;
                }
                *ptr = jump;
                return;
            }
            (*ptr) += 2;
        } else {
            IOLog("ATOM: Bad case in switch\n");
            ctx->ctx->aborted = 1;
            ctx->abort = true;
            return;
        }
    }
    (*ptr) += 2;
}

static void atom_op_beep(atom_exec_context *ctx, int *ptr, int arg)
{
    IOLog("ATOM: BEEP!\n");
}

static void atom_op_postcard(atom_exec_context *ctx, int *ptr, int arg)
{
    uint8_t val = bios_u8(ctx->ctx->bios, (*ptr)++);
    IOLog("ATOM: Postcard 0x%02X\n", val);
}

static void atom_op_savereg(atom_exec_context *ctx, int *ptr, int arg)
{
    /* Linux: no operands, just logs "unimplemented" */
    IOLog("ATOM: savereg (unimplemented)\n");
}

static void atom_op_restorereg(atom_exec_context *ctx, int *ptr, int arg)
{
    /* Linux: no operands, just logs "unimplemented" */
    IOLog("ATOM: restorereg (unimplemented)\n");
}

static void atom_op_debug(atom_exec_context *ctx, int *ptr, int arg)
{
    /* Linux: reads a byte operand */
    uint8_t val = bios_u8(ctx->ctx->bios, (*ptr)++);
    IOLog("ATOM: DEBUG 0x%02X\n", val);
}

static void atom_op_processds(atom_exec_context *ctx, int *ptr, int arg)
{
    /* Linux: val = U16(*ptr); (*ptr) += val + 2; */
    uint16_t val = bios_u16(ctx->ctx->bios, *ptr);
    *ptr += val + 2;
    IOLog("ATOM: PROCESSDS len=%d\n", val);
}

// MARK: - Opcode table (exactly matches Linux)

typedef void (*atom_op_func)(atom_exec_context *ctx, int *ptr, int arg);
typedef struct { atom_op_func func; int arg; } atom_opcode_entry;

static atom_opcode_entry opcode_table[ATOM_OP_CNT] = {
    {NULL, 0},                        // 0
    {atom_op_move, ATOM_ARG_REG},     // 1
    {atom_op_move, ATOM_ARG_PS},      // 2
    {atom_op_move, ATOM_ARG_WS},      // 3
    {atom_op_move, ATOM_ARG_FB},      // 4
    {atom_op_move, ATOM_ARG_PLL},     // 5
    {atom_op_move, ATOM_ARG_MC},      // 6
    {atom_op_and, ATOM_ARG_REG},      // 7
    {atom_op_and, ATOM_ARG_PS},       // 8
    {atom_op_and, ATOM_ARG_WS},       // 9
    {atom_op_and, ATOM_ARG_FB},       // 10
    {atom_op_and, ATOM_ARG_PLL},      // 11
    {atom_op_and, ATOM_ARG_MC},       // 12
    {atom_op_or, ATOM_ARG_REG},       // 13
    {atom_op_or, ATOM_ARG_PS},        // 14
    {atom_op_or, ATOM_ARG_WS},        // 15
    {atom_op_or, ATOM_ARG_FB},        // 16
    {atom_op_or, ATOM_ARG_PLL},       // 17
    {atom_op_or, ATOM_ARG_MC},        // 18
    {atom_op_shift_left, ATOM_ARG_REG},  // 19
    {atom_op_shift_left, ATOM_ARG_PS},   // 20
    {atom_op_shift_left, ATOM_ARG_WS},   // 21
    {atom_op_shift_left, ATOM_ARG_FB},   // 22
    {atom_op_shift_left, ATOM_ARG_PLL},  // 23
    {atom_op_shift_left, ATOM_ARG_MC},   // 24
    {atom_op_shift_right, ATOM_ARG_REG}, // 25
    {atom_op_shift_right, ATOM_ARG_PS},  // 26
    {atom_op_shift_right, ATOM_ARG_WS},  // 27
    {atom_op_shift_right, ATOM_ARG_FB},  // 28
    {atom_op_shift_right, ATOM_ARG_PLL}, // 29
    {atom_op_shift_right, ATOM_ARG_MC},  // 30
    {atom_op_mul, ATOM_ARG_REG},      // 31
    {atom_op_mul, ATOM_ARG_PS},       // 32
    {atom_op_mul, ATOM_ARG_WS},       // 33
    {atom_op_mul, ATOM_ARG_FB},       // 34
    {atom_op_mul, ATOM_ARG_PLL},      // 35
    {atom_op_mul, ATOM_ARG_MC},       // 36
    {atom_op_div, ATOM_ARG_REG},      // 37
    {atom_op_div, ATOM_ARG_PS},       // 38
    {atom_op_div, ATOM_ARG_WS},       // 39
    {atom_op_div, ATOM_ARG_FB},       // 40
    {atom_op_div, ATOM_ARG_PLL},      // 41
    {atom_op_div, ATOM_ARG_MC},       // 42
    {atom_op_add, ATOM_ARG_REG},      // 43
    {atom_op_add, ATOM_ARG_PS},       // 44
    {atom_op_add, ATOM_ARG_WS},       // 45
    {atom_op_add, ATOM_ARG_FB},       // 46
    {atom_op_add, ATOM_ARG_PLL},      // 47
    {atom_op_add, ATOM_ARG_MC},       // 48
    {atom_op_sub, ATOM_ARG_REG},      // 49
    {atom_op_sub, ATOM_ARG_PS},       // 50
    {atom_op_sub, ATOM_ARG_WS},       // 51
    {atom_op_sub, ATOM_ARG_FB},       // 52
    {atom_op_sub, ATOM_ARG_PLL},      // 53
    {atom_op_sub, ATOM_ARG_MC},       // 54
    {atom_op_setport, ATOM_PORT_ATI},   // 55
    {atom_op_setport, ATOM_PORT_PCI},   // 56
    {atom_op_setport, ATOM_PORT_SYSIO}, // 57
    {atom_op_setregblock, 0},           // 58
    {atom_op_setfbbase, 0},             // 59
    {atom_op_compare, ATOM_ARG_REG},    // 60
    {atom_op_compare, ATOM_ARG_PS},     // 61
    {atom_op_compare, ATOM_ARG_WS},     // 62
    {atom_op_compare, ATOM_ARG_FB},     // 63
    {atom_op_compare, ATOM_ARG_PLL},    // 64
    {atom_op_compare, ATOM_ARG_MC},     // 65
    {atom_op_switch, 0},                // 66
    {atom_op_jump, ATOM_COND_ALWAYS},     // 67
    {atom_op_jump, ATOM_COND_EQUAL},      // 68
    {atom_op_jump, ATOM_COND_BELOW},      // 69
    {atom_op_jump, ATOM_COND_ABOVE},      // 70
    {atom_op_jump, ATOM_COND_BELOWOREQUAL},  // 71
    {atom_op_jump, ATOM_COND_ABOVEOREQUAL},  // 72
    {atom_op_jump, ATOM_COND_NOTEQUAL},      // 73
    {atom_op_test, ATOM_ARG_REG},       // 74
    {atom_op_test, ATOM_ARG_PS},        // 75
    {atom_op_test, ATOM_ARG_WS},        // 76
    {atom_op_test, ATOM_ARG_FB},        // 77
    {atom_op_test, ATOM_ARG_PLL},       // 78
    {atom_op_test, ATOM_ARG_MC},        // 79
    {atom_op_delay, ATOM_UNIT_MILLISEC},  // 80
    {atom_op_delay, ATOM_UNIT_MICROSEC},  // 81
    {atom_op_calltable, 0},              // 82
    {atom_op_repeat, 0},                 // 83
    {atom_op_clear, ATOM_ARG_REG},       // 84
    {atom_op_clear, ATOM_ARG_PS},        // 85
    {atom_op_clear, ATOM_ARG_WS},        // 86
    {atom_op_clear, ATOM_ARG_FB},        // 87
    {atom_op_clear, ATOM_ARG_PLL},       // 88
    {atom_op_clear, ATOM_ARG_MC},        // 89
    {atom_op_nop, 0},                    // 90
    {atom_op_eot, 0},                    // 91
    {atom_op_mask, ATOM_ARG_REG},        // 92
    {atom_op_mask, ATOM_ARG_PS},         // 93
    {atom_op_mask, ATOM_ARG_WS},         // 94
    {atom_op_mask, ATOM_ARG_FB},         // 95
    {atom_op_mask, ATOM_ARG_PLL},        // 96
    {atom_op_mask, ATOM_ARG_MC},         // 97
    {atom_op_postcard, 0},               // 98
    {atom_op_beep, 0},                   // 99
    {atom_op_savereg, 0},                // 100
    {atom_op_restorereg, 0},             // 101
    {atom_op_setdatablock, 0},           // 102
    {atom_op_xor, ATOM_ARG_REG},         // 103
    {atom_op_xor, ATOM_ARG_PS},          // 104
    {atom_op_xor, ATOM_ARG_WS},          // 105
    {atom_op_xor, ATOM_ARG_FB},          // 106
    {atom_op_xor, ATOM_ARG_PLL},         // 107
    {atom_op_xor, ATOM_ARG_MC},          // 108
    {atom_op_shl, ATOM_ARG_REG},         // 109
    {atom_op_shl, ATOM_ARG_PS},          // 110
    {atom_op_shl, ATOM_ARG_WS},          // 111
    {atom_op_shl, ATOM_ARG_FB},          // 112
    {atom_op_shl, ATOM_ARG_PLL},         // 113
    {atom_op_shl, ATOM_ARG_MC},          // 114
    {atom_op_shr, ATOM_ARG_REG},         // 115
    {atom_op_shr, ATOM_ARG_PS},          // 116
    {atom_op_shr, ATOM_ARG_WS},          // 117
    {atom_op_shr, ATOM_ARG_FB},          // 118
    {atom_op_shr, ATOM_ARG_PLL},         // 119
    {atom_op_shr, ATOM_ARG_MC},          // 120
    {atom_op_debug, 0},                  // 121
    {atom_op_processds, 0},              // 122
    {atom_op_mul32, ATOM_ARG_PS},        // 123
    {atom_op_mul32, ATOM_ARG_WS},        // 124
    {atom_op_div32, ATOM_ARG_PS},        // 125
    {atom_op_div32, ATOM_ARG_WS},        // 126
};

// MARK: - Execute table

static int atom_execute_table_locked(atom_context *ctx, int index,
                                      uint32_t *params, int params_size)
{
    /* Validate cmd_table pointer itself */
    if (ctx->cmd_table + 5 >= ctx->bios_size) {
        IOLog("ATOM: cmd_table 0x%X past BIOS\n", ctx->cmd_table);
        return -1;
    }

    uint16_t table_list_size = bios_u16(ctx->bios, ctx->cmd_table + ATOM_CT_SIZE_PTR);
    if (index >= table_list_size / 2) {
        IOLog("ATOM: Command %d out of range (list=%d entries)\n",
              index, table_list_size / 2);
        return -1;
    }

    /* Validate table offset pointer read */
    uint32_t off_ptr = ctx->cmd_table + 4 + index * 2;
    if (off_ptr + 1 >= ctx->bios_size) {
        IOLog("ATOM: Table %d offset ptr past BIOS\n", index);
        return -1;
    }

    uint16_t table_offset = bios_u16(ctx->bios, off_ptr);
    if (table_offset == 0) {
        IOLog("ATOM: Command %d null offset\n", index);
        return -1;
    }

    /* Validate table header is within BIOS */
    if (table_offset + ATOM_CT_CODE_PTR >= ctx->bios_size) {
        IOLog("ATOM: Table %d offset 0x%X past BIOS\n", index, table_offset);
        return -1;
    }

    uint16_t table_size = bios_u16(ctx->bios, table_offset + ATOM_CT_SIZE_PTR);
    uint8_t ws_size = bios_u8(ctx->bios, table_offset + ATOM_CT_WS_PTR);
    uint8_t ps_size = bios_u8(ctx->bios, table_offset + ATOM_CT_PS_PTR) & ATOM_CT_PS_MASK;
    uint16_t code_start = table_offset + ATOM_CT_CODE_PTR;

    /* Cap ws/ps sizes to array bounds */
    if (ws_size > 255) ws_size = 255;
    if (ps_size > 64) ps_size = 64;

    IOLog("ATOM: Exec table %d @0x%04X sz=%d ws=%d ps=%d code=0x%04X%s\n",
          index, table_offset, table_size, ws_size, ps_size, code_start,
          ctx->dry_run ? " [DRY-RUN]" : "");

    atom_exec_context ectx;
    ectx.ctx = ctx;
    ectx.ps = params;
    ectx.ps_size = params_size;
    ectx.ws_size = ws_size;
    ectx.ps_shift = ps_size / 4;
    if (!params || ectx.ps_shift > params_size) {
        IOLog("ATOM: Bad parameter space table=%d shift=%d size=%d\n", index, ectx.ps_shift, params_size);
        ctx->aborted = 1;
        return -1;
    }
    if (index == 67)
        IOLog("ATOM: table67 PS0=0x%08X\n", params[0]);
    ectx.start = table_offset;
    ectx.abort = false;
    ectx.last_jump = 0;

    for (int i = 0; i < 256; i++) ectx.ws[i] = 0;

    int ptr = code_start;
    int iterations = 0;
    int max_iter = 5000000;
    #ifdef ATOM_USERSPACE_TRACE
    int trace_limit = 1000;
#else
    int trace_limit = 0;
#endif

    /* Jump-loop detection: track repeated jumps to the same target.
     * In dry-run, polling loops never exit (reg reads return 0).
     * In live mode, allow longer polling loops (e.g., PLL lock / MC training). */
    unsigned jump_target = 0;
    int jump_count = 0;
    int max_jump_loop = ctx->dry_run ? 10000 : 200000;

    while (!ectx.abort && !ctx->aborted &&
           ptr >= 0 && ptr < (int)ctx->bios_size && iterations < max_iter) {
        uint8_t opcode = bios_u8(ctx->bios, ptr++);
        iterations++;

        if (trace_limit && iterations <= 500) {
            IOLog("T%d iter=%d @0x%04X op=0x%02X\n", index, iterations, ptr - 1, opcode);
        }

        if (opcode >= ATOM_OP_CNT) {
            IOLog("ATOM: Bad opcode 0x%02X @%d\n", opcode, ptr - 1);
            break;
        }

        int prev_ptr = ptr;
        atom_opcode_entry *entry = &opcode_table[opcode];
        if (entry->func && opcode > 0) {
            entry->func(&ectx, &ptr, entry->arg);
        } else {
            /* opcode 0 or unimplemented: terminate table (matches Linux kernel) */
            if (opcode != 0)
                IOLog("ATOM: Unimpl opcode 0x%02X @%d\n", opcode, ptr - 1);
            break;
        }

        /* Jump-loop detection: if ptr jumped backward to a previously
         * seen target, count it. Polling loops in dry-run never exit
         * because register reads return 0. */
        if (ptr < prev_ptr) {
            if ((unsigned)ptr == jump_target + ectx.start) {
                jump_count++;
                if (jump_count >= max_jump_loop) {
                    IOLog("ATOM: Polling loop at 0x%04X in table %d "
                          "(%d iterations — %s)\n",
                          ptr, index, jump_count,
                          ctx->dry_run ? "hardware wait, expected in dry-run" :
                          "hardware not responding");
                    if (!ctx->dry_run)
                        ctx->aborted = 1;
                    break;
                }
            } else {
                jump_target = ptr - ectx.start;
                jump_count = 0;
            }
        }
    }

    if (iterations >= max_iter) {
        IOLog("ATOM: Max iterations in table %d\n", index);
        ctx->aborted = 1;
    }

    if (ctx->aborted) {
        IOLog("ATOM: Table %d ABORTED (%d iter)\n", index, iterations);
        return -1;
    }

    IOLog("ATOM: Table %d done (%d iter)\n", index, iterations);
    return 0;
}

// MARK: - Parse ATOM BIOS

atom_context *atom_parse(atom_card_info *card, void *card_ctx,
                                 const uint8_t *bios, uint32_t bios_size)
{
    /* Set global for bounds-checked BIOS accessors */
    g_bios_size = bios_size;

    /* Validate minimum BIOS size */
    if (bios_size < 0x50) {
        IOLog("ATOM: BIOS too small (%d bytes)\n", bios_size);
        return NULL;
    }

    /* Validate BIOS signature 0xAA55 at offset 0 */
    if (bios_u16(bios, 0) != ATOM_BIOS_MAGIC) {
        IOLog("ATOM: Bad BIOS signature 0x%04X\n", bios_u16(bios, 0));
        return NULL;
    }

    /* Read ATOM header pointer from offset 0x48 */
    uint16_t atom_offset = bios_u16(bios, ATOM_ROM_HEADER_PTR);
    if (atom_offset == 0 || atom_offset + 0x22 >= bios_size) {
        IOLog("ATOM: Invalid header pointer 0x%04X\n", atom_offset);
        return NULL;
    }

    /* Validate "ATOM" magic at header + 4 */
    uint32_t magic = bios_u32(bios, atom_offset + ATOM_ROM_MAGIC_PTR);
    if (magic != ATOM_ROM_MAGIC) {
        IOLog("ATOM: Bad magic 0x%08X at offset 0x%04X\n", magic, atom_offset);
        return NULL;
    }

    IOLog("ATOM: Valid header @0x%04X\n", atom_offset);

    atom_context *ctx = (atom_context *)IOMalloc(sizeof(atom_context));
    if (!ctx) return NULL;
    memset(ctx, 0, sizeof(atom_context));

    ctx->card = card;
    ctx->card_ctx = card_ctx;
    ctx->bios = bios;
    ctx->bios_size = bios_size;
    ctx->scratch_size_bytes = sizeof(ctx->scratch);
    ctx->dry_run = 0;
    ctx->aborted = 0;

    /* Read command and data table pointers from ATOM header */
    ctx->cmd_table = bios_u16(bios, atom_offset + ATOM_ROM_CMD_PTR);
    ctx->data_table = bios_u16(bios, atom_offset + ATOM_ROM_DATA_PTR);

    /* Validate cmd_table is within BIOS */
    if (ctx->cmd_table == 0 || ctx->cmd_table + 6 >= bios_size) {
        IOLog("ATOM: Invalid cmd_table 0x%04X\n", ctx->cmd_table);
        IOFree(ctx, sizeof(atom_context));
        return NULL;
    }

    /* Validate data_table is within BIOS (may be 0 if absent) */
    if (ctx->data_table != 0 && ctx->data_table + 0x34 >= bios_size) {
        IOLog("ATOM: Invalid data_table 0x%04X — ignoring\n", ctx->data_table);
        ctx->data_table = 0;
    }

    /* Upstream atom.c treats the word at data_table+0x32 as an absolute ROM
       offset, then skips a four-byte IIO header and scans ATOM_IIO_START
       records using instruction-length walking. */
    if (ctx->data_table) {
        static const uint8_t iio_len[] = { 1, 2, 3, 3, 3, 3, 4, 4, 4, 3 };
        uint32_t base = bios_u16(bios, ctx->data_table + 0x32) + 4;
        uint32_t entries = 0;
        while (base < bios_size && bios_u8(bios, base) == ATOM_IIO_START) {
            uint8_t port = bios_u8(bios, base + 1);
            ctx->iio[port] = base + 2;
            entries++;
            base += 2;
            while (base < bios_size && bios_u8(bios, base) != ATOM_IIO_END) {
                uint8_t op = bios_u8(bios, base);
                if (op >= sizeof(iio_len)) { ctx->aborted = 1; break; }
                base += iio_len[op];
            }
            if (base + 2 >= bios_size || ctx->aborted) break;
            base += 3;
        }
        IOLog("ATOM: IIO entries=%u base=0x%04X\n", entries, base);
    }

    IOLog("ATOM: cmd=0x%04X data=0x%04X\n", ctx->cmd_table, ctx->data_table);
    return ctx;
}

void atom_destroy(atom_context *ctx)
{
    if (ctx) IOFree(ctx, sizeof(atom_context));
}

void atom_set_dry_run(atom_context *ctx, int flag)
{
    if (ctx) ctx->dry_run = flag;
}

// MARK: - ASIC init

int atom_asic_init(atom_context *ctx)
{
    uint32_t params[16] = {0};
    /* Look up FirmwareInfo dynamically from data_table (ATOM_DATA_FWI_PTR = 0x0c). */
    if (ctx->data_table && ctx->data_table + 0x0d < ctx->bios_size) {
        uint16_t fwi = bios_u16(ctx->bios, ctx->data_table + 0x0c);
        if (fwi && fwi + 0x10 <= ctx->bios_size) {
            params[0] = bios_u32(ctx->bios, fwi + 0x08);
            params[1] = bios_u32(ctx->bios, fwi + 0x0c);
            IOLog("ATOM: FirmwareInfo @0x%04X sclk=%u mclk=%u (10kHz)\n",
                  fwi, params[0], params[1]);
        }
    }
    ctx->data_block = 0;
    ctx->reg_block = 0;
    ctx->fb_base = 0;
    ctx->io_mode = ATOM_IO_MM;
    ctx->divmul[0] = 0;
    ctx->divmul[1] = 0;
    IOLog("ATOM: Starting ASIC init%s\n", ctx->dry_run ? " [DRY-RUN]" : "");
    ctx->execute_depth = 0;
    ctx->aborted = 0;
    int r = atom_execute_table_locked(ctx, ATOM_CMD_INIT, params, 16);
    IOLog("ATOM: ASIC init %s (r=%d)%s\n",
          r ? "FAILED" : "complete", r,
          ctx->aborted ? " [ABORTED]" : "");
    return r;
}
