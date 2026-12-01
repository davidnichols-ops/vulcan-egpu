#!/usr/bin/env python3
"""Polaris SDMA0 engine bring-up, ring execution, fence, linear DMA copy,
and end-to-end GPUVM/GART hardware translation proof."""
import json, os, struct, subprocess, sys, tempfile, time
from pathlib import Path

APP = '/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'evidence/engines/sdma0-exec-proof.json'

# BAR5 byte offsets
SRBM_GFX_CNTL               = 0x0e44
HDP_FLUSH                   = 0x5480
HDP_INVALIDATE              = 0x2f30
MC_VM_FB_LOCATION           = 0x2024
VM_INVALIDATE_REQUEST       = 0x051e * 4
VM_CTX0_FAULT_STATUS        = 0x0537 * 4  # mmVM_CONTEXT1_PROTECTION_FAULT_STATUS is 0x537? We'll log raw if needed

SDMA0_CNTL                  = 0xd010
SDMA0_TILING_CONFIG         = 0xd018
SDMA0_SEM_WAIT_FAIL_TIMER   = 0xd024
SDMA0_STATUS_REG            = 0xd034
SDMA0_F32_CNTL              = 0xd048
SDMA0_GFX_RB_CNTL           = 0xd200
SDMA0_GFX_RB_BASE           = 0xd204
SDMA0_GFX_RB_BASE_HI        = 0xd208
SDMA0_GFX_RB_RPTR           = 0xd20c
SDMA0_GFX_RB_WPTR           = 0xd210
SDMA0_GFX_RB_WPTR_POLL_CNTL = 0xd214
SDMA0_GFX_RB_RPTR_ADDR_HI   = 0xd220
SDMA0_GFX_RB_RPTR_ADDR_LO   = 0xd224
SDMA0_GFX_IB_CNTL           = 0xd228
SDMA0_GFX_IB_RPTR           = 0xd22c
SDMA0_GFX_IB_OFFSET         = 0xd230
SDMA0_GFX_DOORBELL          = 0xd248
SDMA0_GFX_VIRTUAL_ADDR      = 0xd29c
SDMA0_GFX_APE1_CNTL         = 0xd2a0

# SDMA v3 packet opcodes
SDMA_OP_NOP                 = 0
SDMA_OP_COPY                = 1
SDMA_SUBOP_COPY_LINEAR      = 0
SDMA_OP_WRITE               = 2
SDMA_SUBOP_WRITE_LINEAR     = 0
SDMA_OP_FENCE               = 5

def run(args, timeout=30):
    r = subprocess.run([APP, *map(str, args)], text=True, capture_output=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{args[0]} failed: {r.stdout} {r.stderr}")
    return r.stdout

def rr(off): return int(run(['readreg', hex(off)]).strip().split()[-1], 16)
def wr(off, val): run(['writereg', hex(off), hex(val & 0xffffffff)])
def rb(off): return int(run(['readbar0', hex(off)]).strip().split()[-1], 16)
def wb(off, val): run(['writebar0', hex(off), hex(val & 0xffffffff)])

def stream(cmd, writes):
    fd, path = tempfile.mkstemp(prefix='vulcan-sdma-', suffix='.bin')
    os.close(fd)
    try:
        with open(path, 'wb') as f:
            f.write(b'VSW1' + struct.pack('<I', len(writes)))
            for off, val in writes:
                f.write(struct.pack('<II', off, val & 0xffffffff))
        run([cmd, path])
    finally:
        try: os.unlink(path)
        except FileNotFoundError: pass

def hdp_sync():
    wr(HDP_FLUSH, 1); rr(HDP_FLUSH)
    wr(HDP_INVALIDATE, 1); rr(HDP_INVALIDATE)

def main():
    ev = {'schema': 'vulcan.sdma0-exec-proof.v1', 'startedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    try:
        fb_loc = rr(MC_VM_FB_LOCATION)
        vram_start = (fb_loc & 0xffff) << 24
        ring_bar0 = 0x02000000
        ring_dwords = 1024  # 4 KiB
        rb_bufsz = 10       # log2(1024)
        wb_bar0   = 0x02010000
        src_bar0  = 0x02020000
        dst_bar0  = 0x02030000

        ring_mc   = vram_start + ring_bar0
        rptr_mc   = vram_start + wb_bar0 + 0x00
        test_mc   = vram_start + wb_bar0 + 0x10
        fence_mc  = vram_start + wb_bar0 + 0x20
        src_mc    = vram_start + src_bar0
        dst_mc    = vram_start + dst_bar0

        ev['layout'] = {
            'fbLocation': hex(fb_loc), 'vramStart': hex(vram_start),
            'ringMc': hex(ring_mc), 'rptrWbMc': hex(rptr_mc),
            'testWriteMc': hex(test_mc), 'fenceMc': hex(fence_mc),
            'srcMc': hex(src_mc), 'dstMc': hex(dst_mc),
        }

        ev['pre'] = {
            'SDMA0_STATUS_REG': hex(rr(SDMA0_STATUS_REG)),
            'SDMA0_F32_CNTL': hex(rr(SDMA0_F32_CNTL)),
            'SDMA0_CNTL': hex(rr(SDMA0_CNTL)),
            'SDMA0_GFX_RB_CNTL': hex(rr(SDMA0_GFX_RB_CNTL)),
            'SDMA0_GFX_RB_RPTR': hex(rr(SDMA0_GFX_RB_RPTR)),
            'SDMA0_GFX_RB_WPTR': hex(rr(SDMA0_GFX_RB_WPTR)),
        }

        # 1. Stop & halt SDMA0 before programming
        cntl = rr(SDMA0_CNTL) & ~0x40000
        wr(SDMA0_CNTL, cntl)
        wr(SDMA0_GFX_RB_CNTL, rr(SDMA0_GFX_RB_CNTL) & ~1)
        wr(SDMA0_GFX_IB_CNTL, rr(SDMA0_GFX_IB_CNTL) & ~1)
        wr(SDMA0_F32_CNTL, rr(SDMA0_F32_CNTL) | 1)

        # 2. Clear ring buffer, writeback slots, and DMA buffers in VRAM
        init_bar0 = [(ring_bar0 + i*4, 0) for i in range(ring_dwords)]
        init_bar0 += [
            (wb_bar0 + 0x00, 0x11111111),  # RPTR writeback sentinel
            (wb_bar0 + 0x10, 0xCAFEDEAD),  # test write sentinel
            (wb_bar0 + 0x20, 0x22222222),  # fence sentinel
        ]
        copy_dwords = 64  # 256 bytes
        src_pattern = [0xA5000000 | (i * 0x010101) for i in range(copy_dwords)]
        init_bar0 += [(src_bar0 + i*4, v) for i, v in enumerate(src_pattern)]
        init_bar0 += [(dst_bar0 + i*4, 0x00000000) for i in range(copy_dwords)]
        stream('streambar0', init_bar0)
        hdp_sync()

        # 3. Program SDMA0 per-VMID apertures and ring registers (matching sdma_v3_0_gfx_resume)
        regs = []
        for vmid in range(16):
            regs.append((SRBM_GFX_CNTL, vmid))
            regs.append((SDMA0_GFX_VIRTUAL_ADDR, 0))
            regs.append((SDMA0_GFX_APE1_CNTL, 0))
        regs.append((SRBM_GFX_CNTL, 0))
        regs.append((SDMA0_SEM_WAIT_FAIL_TIMER, 0))

        rb_cntl = (rb_bufsz << 1) | (1 << 12) | (4 << 16)  # RB_SIZE=10, RPTR_WRITEBACK_ENABLE=1, timer=4
        regs.append((SDMA0_GFX_RB_CNTL, rb_cntl))
        regs.append((SDMA0_GFX_RB_RPTR, 0))
        regs.append((SDMA0_GFX_RB_WPTR, 0))
        regs.append((SDMA0_GFX_IB_RPTR, 0))
        regs.append((SDMA0_GFX_IB_OFFSET, 0))
        regs.append((SDMA0_GFX_RB_RPTR_ADDR_HI, (rptr_mc >> 32) & 0xffffffff))
        regs.append((SDMA0_GFX_RB_RPTR_ADDR_LO, rptr_mc & 0xfffffffc))
        regs.append((SDMA0_GFX_RB_BASE, (ring_mc >> 8) & 0xffffffff))
        regs.append((SDMA0_GFX_RB_BASE_HI, (ring_mc >> 40) & 0xffffffff))
        regs.append((SDMA0_GFX_DOORBELL, 0))
        regs.append((SDMA0_GFX_RB_WPTR_POLL_CNTL, 0))
        regs.append((SDMA0_GFX_RB_CNTL, rb_cntl | 1))  # RB_ENABLE=1
        regs.append((SDMA0_GFX_IB_CNTL, 1))            # IB_ENABLE=1
        stream('streamregs', regs)

        # Unhalt SDMA0 F32 microcontroller
        wr(SDMA0_F32_CNTL, rr(SDMA0_F32_CNTL) & ~1)
        time.sleep(0.01)

        # 4. Emit packets into ring:
        #    (a) SDMA_OP_WRITE linear: write 0xDEADBEEF to test_mc
        #    (b) SDMA_OP_COPY linear: copy 256 bytes from src_mc to dst_mc
        #    (c) SDMA_OP_NOP + SDMA_OP_FENCE: write 0x56554C43 ("VULC") to fence_mc
        pkts = [
            # WRITE_LINEAR (5 dwords)
            SDMA_OP_WRITE | (SDMA_SUBOP_WRITE_LINEAR << 8),
            test_mc & 0xffffffff,
            (test_mc >> 32) & 0xffffffff,
            1,
            0xDEADBEEF,
            # COPY_LINEAR (7 dwords)
            SDMA_OP_COPY | (SDMA_SUBOP_COPY_LINEAR << 8),
            copy_dwords * 4,
            0,
            src_mc & 0xffffffff,
            (src_mc >> 32) & 0xffffffff,
            dst_mc & 0xffffffff,
            (dst_mc >> 32) & 0xffffffff,
            # NOP + FENCE (5 dwords)
            SDMA_OP_NOP,
            SDMA_OP_FENCE,
            fence_mc & 0xffffffff,
            (fence_mc >> 32) & 0xffffffff,
            0x56554C43,
        ]
        wptr_dw = len(pkts)
        stream('streambar0', [(ring_bar0 + i*4, v) for i, v in enumerate(pkts)])
        hdp_sync()

        # Submit! SDMA3 WPTR is in BYTES (dw << 2)
        wr(SDMA0_GFX_RB_WPTR, wptr_dw << 2)

        t0 = time.time()
        rptr = 0
        fence_val = 0
        for _ in range(100):
            time.sleep(0.005)
            hdp_sync()
            rptr = rr(SDMA0_GFX_RB_RPTR)
            fence_val = rb(wb_bar0 + 0x20)
            if rptr == (wptr_dw << 2) and fence_val == 0x56554C43:
                break
        dt = time.time() - t0

        hdp_sync()
        test_val = rb(wb_bar0 + 0x10)
        rptr_wb = rb(wb_bar0 + 0x00)
        dst_readback = [rb(dst_bar0 + i*4) for i in range(copy_dwords)]
        copy_mismatches = [
            {'index': i, 'expected': hex(src_pattern[i]), 'actual': hex(dst_readback[i])}
            for i in range(copy_dwords) if dst_readback[i] != src_pattern[i]
        ]

        ev['directVramTest'] = {
            'submittedDwords': wptr_dw,
            'expectedRptrBytes': wptr_dw << 2,
            'actualRptrBytes': rptr,
            'rptrWriteback': hex(rptr_wb),
            'testWriteExpected': '0xdeadbeef',
            'testWriteActual': hex(test_val),
            'fenceExpected': '0x56554c43',
            'fenceActual': hex(fence_val),
            'copyBytes': copy_dwords * 4,
            'copyMismatches': len(copy_mismatches),
            'firstMismatch': copy_mismatches[:4],
            'seconds': dt,
            'pass': (rptr == (wptr_dw << 2) and test_val == 0xDEADBEEF and fence_val == 0x56554C43 and len(copy_mismatches) == 0),
        }

        # 5. End-to-end GPUVM / GART translation test (only if direct VRAM test passed!)
        gart_pass = False
        if ev['directVramTest']['pass']:
            gart_table_bar0 = 0x0f000000
            gart_va = 0x00100000
            gart_phys_bar0 = 0x00200000  # BAR0 offset 0x200000
            # On gfx8 dGPU, VRAM PTE (SYSTEM=0) uses physical VRAM address (offset 0x00200000) or MC address?
            # Let's check VRAM offset (0x00200000) with VALID(1)|READABLE(0x20)|WRITEABLE(0x40) = 0x61!
            pte_idx = gart_va // 4096
            pte_bar0 = gart_table_bar0 + pte_idx * 8
            pte_val = (gart_phys_bar0 & 0x0000fffffffff000) | 0x61
            wb(gart_phys_bar0, 0x33333333)
            wb(pte_bar0, pte_val & 0xffffffff)
            wb(pte_bar0 + 4, (pte_val >> 32) & 0xffffffff)
            hdp_sync()
            wr(VM_INVALIDATE_REQUEST, 1)
            rr(VM_INVALIDATE_REQUEST)

            pkts2 = [
                SDMA_OP_WRITE | (SDMA_SUBOP_WRITE_LINEAR << 8),
                gart_va & 0xffffffff,
                0,
                1,
                0xCAFEBABE,
                SDMA_OP_NOP,
                SDMA_OP_FENCE,
                fence_mc & 0xffffffff,
                (fence_mc >> 32) & 0xffffffff,
                0x56554C44,  # "VULD"
            ]
            stream('streambar0', [(ring_bar0 + (wptr_dw + i)*4, v) for i, v in enumerate(pkts2)])
            hdp_sync()
            wptr2 = wptr_dw + len(pkts2)
            wr(SDMA0_GFX_RB_WPTR, wptr2 << 2)
            for _ in range(100):
                time.sleep(0.005)
                hdp_sync()
                if rr(SDMA0_GFX_RB_RPTR) == (wptr2 << 2) and rb(wb_bar0 + 0x20) == 0x56554C44:
                    break
            hdp_sync()
            translated_val = rb(gart_phys_bar0)
            gart_pass = (translated_val == 0xCAFEBABE)
            ev['gartTranslationTest'] = {
                'gpuVa': hex(gart_va),
                'pte': hex(pte_val),
                'targetBar0Offset': hex(gart_phys_bar0),
                'expected': '0xcafebabe',
                'actual': hex(translated_val),
                'rptrBytes': rr(SDMA0_GFX_RB_RPTR),
                'fenceActual': hex(rb(wb_bar0 + 0x20)),
                'pass': gart_pass,
            }

        ev['post'] = {
            'SDMA0_STATUS_REG': hex(rr(SDMA0_STATUS_REG)),
            'SDMA0_F32_CNTL': hex(rr(SDMA0_F32_CNTL)),
            'SDMA0_GFX_RB_RPTR': hex(rr(SDMA0_GFX_RB_RPTR)),
            'SDMA0_GFX_RB_WPTR': hex(rr(SDMA0_GFX_RB_WPTR)),
            'GRBM_STATUS': hex(rr(0x8010)),
        }
        ev['result'] = 'PASS_SDMA0_EXEC_AND_GART' if (ev['directVramTest']['pass'] and gart_pass) else (
            'PASS_SDMA0_EXEC_ONLY' if ev['directVramTest']['pass'] else 'FAIL_SDMA0_EXEC'
        )
        rc = 0 if ev['directVramTest']['pass'] else 1
    except Exception as e:
        ev['result'] = 'ERROR_SDMA0_EXEC'
        ev['error'] = str(e)
        rc = 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ev, indent=2, sort_keys=True) + '\n')
    print(json.dumps({
        'result': ev['result'],
        'output': str(OUT),
        'directVramTest': ev.get('directVramTest'),
        'gartTranslationTest': ev.get('gartTranslationTest'),
        'error': ev.get('error'),
    }, indent=2))
    return rc

if __name__ == '__main__':
    sys.exit(main())
