#!/usr/bin/env python3
"""Polaris GFX8 Command Processor (PFP/ME/CE + RB0) bring-up and PM4 ring proof."""
import json, os, struct, subprocess, sys, tempfile, time
from pathlib import Path

APP = '/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'evidence/engines/gfx-cp-ring-proof.json'

# BAR5 byte offsets
HDP_FLUSH                    = 0x5480
HDP_INVALIDATE               = 0x2f30
MC_VM_FB_LOCATION            = 0x2024
GRBM_CNTL                    = 0x8000
GRBM_STATUS                  = 0x8010
GRBM_STATUS2                 = 0x8008
CP_ME_CNTL                   = 0x86d8
CP_RB0_RPTR                  = 0x8700
CP_RB_WPTR_DELAY             = 0x8704
CP_RB0_BASE                  = 0xc100
CP_RB0_CNTL                  = 0xc104
CP_RB0_RPTR_ADDR             = 0xc10c
CP_RB0_RPTR_ADDR_HI          = 0xc110
CP_RB0_WPTR                  = 0xc114
CP_RB_WPTR_POLL_ADDR_LO      = 0xc118
CP_RB_WPTR_POLL_ADDR_HI      = 0xc11c
CP_DEVICE_ID                 = 0xc12c
CP_ENDIAN_SWAP               = 0xc140
CP_RB_VMID                   = 0xc144
CP_RB_DOORBELL_CONTROL       = 0xc164
CP_MAX_CONTEXT               = 0xc2b8
CP_RB0_BASE_HI               = 0xc2c4
SCRATCH_REG0                 = 0x30100

mmSCRATCH_REG0               = 0xc040
PACKET3_SET_UCONFIG_REG_START = 0xc000
PACKET3_NOP                  = 0x10
PACKET3_WRITE_DATA           = 0x37
PACKET3_SET_UCONFIG_REG      = 0x79

def PACKET3(op, n):
    return (3 << 30) | ((op & 0xff) << 8) | ((n & 0x3fff) << 16)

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
    fd, path = tempfile.mkstemp(prefix='vulcan-gfx-', suffix='.bin')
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
    ev = {'schema': 'vulcan.gfx-cp-ring-proof.v1', 'startedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    try:
        fb_loc = rr(MC_VM_FB_LOCATION)
        vram_start = (fb_loc & 0xffff) << 24

        ring_bar0 = 0x02100000
        ring_bytes = 4096   # 1024 dwords = 512 qwords -> rb_bufsz = 9
        ring_dwords = ring_bytes // 4
        rb_bufsz = 9        # log2(ring_bytes / 8)

        wb_bar0   = 0x02110000
        ring_mc   = vram_start + ring_bar0
        rptr_mc   = vram_start + wb_bar0 + 0x00
        wpoll_mc  = vram_start + wb_bar0 + 0x08
        vram_mc   = vram_start + wb_bar0 + 0x10
        gart_va   = 0x00100010  # already mapped in GART page 0x100000 -> BAR0 0x200000!
        gart_bar0 = 0x00200010

        ev['layout'] = {
            'vramStart': hex(vram_start), 'ringMc': hex(ring_mc),
            'rptrWbMc': hex(rptr_mc), 'vramTargetMc': hex(vram_mc),
            'gartTargetVa': hex(gart_va), 'gartTargetBar0': hex(gart_bar0),
        }

        # 1. Halt CP before programming
        wr(CP_ME_CNTL, rr(CP_ME_CNTL) | 0x15000000)
        wr(GRBM_CNTL, 0xff)

        # 2. Clear ring with single-dword NOP (0xffff1000) and init targets
        init_bar0 = [(ring_bar0 + i*4, 0xffff1000) for i in range(ring_dwords)]
        init_bar0 += [
            (wb_bar0 + 0x00, 0x11111111),
            (wb_bar0 + 0x08, 0x00000000),
            (wb_bar0 + 0x10, 0xCAFEDEAD),
            (gart_bar0,      0x44444444),
        ]
        stream('streambar0', init_bar0)
        hdp_sync()
        wr(SCRATCH_REG0, 0xCAFEDEAD)

        # 3. Configure CP_RB0 (exact gfx_v8_0_cp_gfx_resume sequence)
        rb_cntl = (rb_bufsz & 0x3f) | ((rb_bufsz - 2) << 8) | (3 << 15) | (1 << 22)
        stream('streamregs', [
            (CP_RB_WPTR_DELAY, 0),
            (CP_RB_VMID, 0),
            (CP_RB0_CNTL, rb_cntl),
            (CP_RB0_CNTL, rb_cntl | 0x80000000),  # RB_RPTR_WR_ENA
            (CP_RB0_WPTR, 0),
            (CP_RB0_RPTR_ADDR, rptr_mc & 0xfffffffc),
            (CP_RB0_RPTR_ADDR_HI, (rptr_mc >> 32) & 0xff),
            (CP_RB_WPTR_POLL_ADDR_LO, wpoll_mc & 0xffffffff),
            (CP_RB_WPTR_POLL_ADDR_HI, (wpoll_mc >> 32) & 0xffffffff),
        ])
        time.sleep(0.005)
        stream('streamregs', [
            (CP_RB0_CNTL, rb_cntl),
            (CP_RB0_BASE, (ring_mc >> 8) & 0xffffffff),
            (CP_RB0_BASE_HI, (ring_mc >> 40) & 0xffffffff),
            (CP_RB_DOORBELL_CONTROL, 0),
            (CP_MAX_CONTEXT, 7),
            (CP_ENDIAN_SWAP, 0),
            (CP_DEVICE_ID, 1),
        ])

        # 4. Unhalt CE, PFP, ME!
        wr(CP_ME_CNTL, rr(CP_ME_CNTL) & ~0x15000000)
        time.sleep(0.01)

        # 5. Build PM4 packets:
        #    (a) SET_UCONFIG_REG: SCRATCH_REG0 = 0xDEADBEEF
        #    (b) WRITE_DATA (DST_SEL=5 mem, WR_CONFIRM): vram_mc = 0x56554C43
        #    (c) WRITE_DATA (DST_SEL=5 mem, WR_CONFIRM): gart_va = 0x1337C0DE
        pkts = [
            PACKET3(PACKET3_SET_UCONFIG_REG, 1),
            mmSCRATCH_REG0 - PACKET3_SET_UCONFIG_REG_START,
            0xDEADBEEF,

            PACKET3(PACKET3_WRITE_DATA, 3),
            (5 << 8) | (1 << 20),  # DST_SEL(5=memory) | WR_CONFIRM
            vram_mc & 0xffffffff,
            (vram_mc >> 32) & 0xffffffff,
            0x56554C43,

            PACKET3(PACKET3_WRITE_DATA, 3),
            (5 << 8) | (1 << 20),
            gart_va & 0xffffffff,
            0,
            0x1337C0DE,
        ]
        # Pad to 16 dwords (qword / block friendly)
        while len(pkts) % 8 != 0:
            pkts.append(0xffff1000)

        stream('streambar0', [(ring_bar0 + i*4, v) for i, v in enumerate(pkts)])
        hdp_sync()

        # Submit! GFX CP WPTR is in dwords
        wptr = len(pkts)
        wr(CP_RB0_WPTR, wptr)
        rr(CP_RB0_WPTR)

        t0 = time.time()
        rptr = 0; scratch = 0; vram_val = 0; gart_val = 0
        for _ in range(100):
            time.sleep(0.005)
            hdp_sync()
            rptr = rr(CP_RB0_RPTR)
            scratch = rr(SCRATCH_REG0)
            vram_val = rb(wb_bar0 + 0x10)
            gart_val = rb(gart_bar0)
            if rptr == wptr and scratch == 0xDEADBEEF and vram_val == 0x56554C43 and gart_val == 0x1337C0DE:
                break
        dt = time.time() - t0

        rptr_wb = rb(wb_bar0 + 0x00)
        passed = (rptr == wptr and scratch == 0xDEADBEEF and vram_val == 0x56554C43 and gart_val == 0x1337C0DE)

        ev['pm4Test'] = {
            'submittedDwords': wptr,
            'actualRptr': rptr,
            'rptrWriteback': hex(rptr_wb),
            'scratchReg0': hex(scratch),
            'vramWrite': hex(vram_val),
            'gartWrite': hex(gart_val),
            'seconds': dt,
            'pass': passed,
        }
        ev['post'] = {
            'CP_ME_CNTL': hex(rr(CP_ME_CNTL)),
            'CP_RB0_RPTR': hex(rptr),
            'CP_RB0_WPTR': hex(rr(CP_RB0_WPTR)),
            'GRBM_STATUS': hex(rr(GRBM_STATUS)),
            'GRBM_STATUS2': hex(rr(GRBM_STATUS2)),
        }
        ev['result'] = 'PASS_GFX_CP_RING' if passed else 'FAIL_GFX_CP_RING'
        rc = 0 if passed else 1
    except Exception as e:
        ev['result'] = 'ERROR_GFX_CP_RING'
        ev['error'] = str(e)
        rc = 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ev, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'result': ev['result'], 'output': str(OUT), 'pm4Test': ev.get('pm4Test'), 'post': ev.get('post'), 'error': ev.get('error')}, indent=2))
    return rc

if __name__ == '__main__':
    sys.exit(main())
