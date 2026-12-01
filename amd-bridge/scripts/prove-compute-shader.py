#!/usr/bin/env python3
"""Dispatch a real GCN3 (gfx803 / Polaris) compute shader on the RX 470 8GB
shader cores (64-lane wavefront) via the live GFX CP RB0 ring and verify all
64 computed outputs in VRAM."""
import json, os, struct, subprocess, sys, tempfile, time
from pathlib import Path

APP = '/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'evidence/engines/compute-shader-proof.json'

# BAR5 byte offsets
SRBM_GFX_CNTL      = 0x0e44
HDP_ADDR_CONFIG    = 0x2f48
HDP_FLUSH          = 0x5480
HDP_INVALIDATE     = 0x2f30
MC_VM_FB_LOCATION  = 0x2024
GRBM_STATUS        = 0x8010
GRBM_STATUS2       = 0x8008
CP_RB0_RPTR        = 0x8700
CP_RB0_WPTR        = 0xc114
PA_SC_FIFO_SIZE    = 0x8bcc
SH_MEM_BASES       = 0x8c28
SH_MEM_APE1_BASE   = 0x8c2c
SH_MEM_APE1_LIMIT  = 0x8c30
SH_MEM_CONFIG      = 0x8c34
SH_STATIC_MEM_CFG  = 0x9604
GB_ADDR_CONFIG     = 0x98f8
SPI_ARB_PRIORITY   = 0xc700
SPI_RES_CU_0       = 0xc770
SPI_RES_CU_1       = 0xc774
SPI_RES_EN_CU_0    = 0xc798
SPI_RES_EN_CU_1    = 0xc79c
PA_SC_RASTER_CFG   = 0x28350
PA_SC_RASTER_CFG_1 = 0x28354
GRBM_GFX_INDEX     = 0x30800

# SH register dword offsets (relative to PACKET3_SET_SH_REG_START = 0x2c00)
SH_START                         = 0x2c00
mmCOMPUTE_START_X                = 0x2e04
mmCOMPUTE_NUM_THREAD_X           = 0x2e07
mmCOMPUTE_PGM_LO                 = 0x2e0c
mmCOMPUTE_PGM_RSRC1              = 0x2e12
mmCOMPUTE_RESOURCE_LIMITS        = 0x2e15
mmCOMPUTE_STATIC_THREAD_MGMT_SE0 = 0x2e16
mmCOMPUTE_STATIC_THREAD_MGMT_SE2 = 0x2e19
mmCOMPUTE_USER_DATA_0            = 0x2e40

PACKET3_DISPATCH_DIRECT = 0x15
PACKET3_CONTEXT_CONTROL = 0x28
PACKET3_WRITE_DATA      = 0x37
PACKET3_EVENT_WRITE     = 0x46
PACKET3_ACQUIRE_MEM     = 0x58
PACKET3_SET_SH_REG      = 0x76

def PACKET3(op, n):
    return (3 << 30) | ((op & 0xff) << 8) | ((n & 0x3fff) << 16)

def PACKET3_COMPUTE(op, n):
    return PACKET3(op, n) | (1 << 1)

def set_sh_reg(reg_dw, vals):
    return [PACKET3_COMPUTE(PACKET3_SET_SH_REG, len(vals)), reg_dw - SH_START, *vals]

# Verified gfx803 (VI) ISA encoders (matched against LLVM test/MC/AMDGPU/gfx8_asm_*.s)
def vop2(op, vdst, vsrc1, src0):
    return ((op & 0x3f) << 25) | ((vdst & 0xff) << 17) | ((vsrc1 & 0xff) << 9) | (src0 & 0x1ff)

def vop1(op, vdst, src0):
    return 0x7e000000 | ((vdst & 0xff) << 17) | ((op & 0xff) << 9) | (src0 & 0x1ff)

def build_shader():
    # Inputs: s[0:1] = in_ptr, s[2:3] = out_ptr, v0 = thread_id (0..63)
    # Computes for each lane i in 0..63:
    #   out[i] = (in[i] * 3 + (i ^ 0x56554C43)) & 0xffffffff
    V_LSHLREV_B32 = 0x12
    V_XOR_B32     = 0x15
    V_ADD_U32     = 0x19
    V_MOV_B32     = 0x01
    IMM = lambda k: 0x80 + k
    VGPR = lambda n: 0x100 + n
    LIT = 0xff

    return [
        # v1 = v0 << 2  (byte offset = tid * 4)
        vop2(V_LSHLREV_B32, 1, 0, IMM(2)),
        # v[2:3] = in_ptr + v1
        vop2(V_ADD_U32, 2, 1, 0),            # v2 = s0 + v1
        vop1(V_MOV_B32, 3, 1),               # v3 = s1
        # flat_load_dword v6, v[2:3] glc slc
        0xdc530000, (6 << 24) | 2,
        # v[4:5] = out_ptr + v1
        vop2(V_ADD_U32, 4, 1, 2),            # v4 = s2 + v1
        vop1(V_MOV_B32, 5, 3),               # v5 = s3
        # s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
        0xbf8c0000,
        # v7 = (v6 << 1) + v6  (= in[tid] * 3)
        vop2(V_LSHLREV_B32, 7, 6, IMM(1)),
        vop2(V_ADD_U32, 7, 7, VGPR(6)),
        # v8 = 0x56554C43 ^ v0
        vop2(V_XOR_B32, 8, 0, LIT),
        0x56554C43,
        # v7 = v7 + v8
        vop2(V_ADD_U32, 7, 8, VGPR(7)),
        # flat_store_dword v[4:5], v7 glc slc
        0xdc730000, (7 << 8) | 4,
        # s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
        0xbf8c0000,
        # s_endpgm
        0xbf810000,
    ]

def run(args, timeout=30):
    r = subprocess.run([APP, *map(str, args)], text=True, capture_output=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{args[0]} failed: {r.stdout} {r.stderr}")
    return r.stdout

def rr(off): return int(run(['readreg', hex(off)]).strip().split()[-1], 16)
def wr(off, val): run(['writereg', hex(off), hex(val & 0xffffffff)])
def rb(off): return int(run(['readbar0', hex(off)]).strip().split()[-1], 16)

def stream(cmd, writes):
    fd, path = tempfile.mkstemp(prefix='vulcan-cs-', suffix='.bin')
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
    ev = {'schema': 'vulcan.compute-shader-proof.v1', 'startedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    try:
        fb_loc = rr(MC_VM_FB_LOCATION)
        vram_start = (fb_loc & 0xffff) << 24

        ring_bar0   = 0x02100000
        ring_dwords = 1024
        shader_bar0 = 0x02200000
        in_bar0     = 0x02210000
        out_bar0    = 0x02220000
        fence_bar0  = 0x02230000

        shader_mc = vram_start + shader_bar0
        in_mc     = vram_start + in_bar0
        out_mc    = vram_start + out_bar0
        fence_mc  = vram_start + fence_bar0

        # 1. Polaris10 GFX8 constants + golden settings + SH_MEM for VMID 0
        pa_sc_fifo = (0x20 << 0) | (0x100 << 6) | (0x30 << 15) | (0x130 << 23)
        spi_arb = (2 << 0) | (2 << 3) | (2 << 6) | (2 << 9)
        stream('streamregs', [
            (GRBM_GFX_INDEX, 0xe0000000),
            (GB_ADDR_CONFIG, 0x22011003),
            (HDP_ADDR_CONFIG, 0x22011003),
            (PA_SC_RASTER_CFG, 0x16000012),
            (PA_SC_RASTER_CFG_1, 0x0000002a),
            (PA_SC_FIFO_SIZE, pa_sc_fifo),
            (SPI_ARB_PRIORITY, spi_arb),
            (SPI_RES_CU_0, 0x00000800),
            (SPI_RES_CU_1, 0x00000800),
            (SPI_RES_EN_CU_0, 0x00ff7fbf),
            (SPI_RES_EN_CU_1, 0x00ff7faf),
            (SH_STATIC_MEM_CFG, 1 | (1 << 1) | (3 << 3)),
            (SRBM_GFX_CNTL, 0),
            (SH_MEM_CONFIG, (3 << 3) | (3 << 5) | (3 << 8)),  # UNALIGNED | DEFAULT_MTYPE=UC | APE1_MTYPE=UC
            (SH_MEM_BASES, 0x60006000),
            (SH_MEM_APE1_BASE, 1),
            (SH_MEM_APE1_LIMIT, 0),
        ])

        # 2. Upload shader binary, 64 input dwords, zero 64 output dwords + fence
        shader = build_shader()
        n_lanes = 64
        inputs = [(0x01000000 + i * 0x12345) & 0xffffffff for i in range(n_lanes)]
        expected = [((inputs[i] * 3) + (i ^ 0x56554C43)) & 0xffffffff for i in range(n_lanes)]

        uploads = [(shader_bar0 + i*4, w) for i, w in enumerate(shader)]
        uploads += [(in_bar0 + i*4, v) for i, v in enumerate(inputs)]
        uploads += [(out_bar0 + i*4, 0xBAD00000 | i) for i in range(n_lanes)]
        uploads += [(fence_bar0, 0x11111111)]
        stream('streambar0', uploads)
        hdp_sync()

        # 3. Build PM4 compute dispatch packets for GFX RB0
        #    VGPRS=2 (12 VGPRs), SGPRS=1 (16 SGPRs), FLOAT_MODE=0xc0, DX10_CLAMP=1
        rsrc1 = 2 | (1 << 6) | (0xc0 << 12) | (1 << 21)
        #    USER_SGPR=4 (s0..s3), TGID_X_EN=1, TIDIG_COMP_CNT=0 (v0=tid.x)
        rsrc2 = (4 << 1) | (1 << 7)

        coher_all = (1 << 18) | (1 << 22) | (1 << 23) | (1 << 27) | (1 << 29)
        acquire_mem = [
            PACKET3(PACKET3_ACQUIRE_MEM, 5),
            coher_all,
            0xffffffff,
            0xff,
            0,
            0,
            0x0000000a,
        ]

        pkts = []
        # Context control + invalidate shader I$/K$/L1/L2 before dispatch
        pkts += [PACKET3(PACKET3_CONTEXT_CONTROL, 1), 0x80000000, 0x80000000]
        pkts += acquire_mem
        # Explicitly initialize ALL COMPUTE_* SH registers (cold SH SRAM has random power-on bits!)
        pkts += set_sh_reg(mmCOMPUTE_START_X, [0, 0, 0])                 # START_X/Y/Z
        pkts += set_sh_reg(mmCOMPUTE_NUM_THREAD_X, [64, 1, 1])           # NUM_THREAD_X/Y/Z
        pkts += set_sh_reg(0x2e0a, [0, 0])                               # PIPELINESTAT_ENABLE, PERFCOUNT_ENABLE
        pkts += set_sh_reg(mmCOMPUTE_PGM_LO, [(shader_mc >> 8) & 0xffffffff, (shader_mc >> 40) & 0xffffffff])
        pkts += set_sh_reg(0x2e0e, [0, 0, 0, 0])                         # TBA_LO/HI, TMA_LO/HI
        pkts += set_sh_reg(mmCOMPUTE_PGM_RSRC1, [rsrc1, rsrc2, 0, 0])    # RSRC1, RSRC2, VMID=0, RESOURCE_LIMITS=0
        pkts += set_sh_reg(mmCOMPUTE_STATIC_THREAD_MGMT_SE0, [0xffffffff, 0xffffffff, 0])  # SE0, SE1, TMPRING_SIZE=0
        pkts += set_sh_reg(mmCOMPUTE_STATIC_THREAD_MGMT_SE2, [0xffffffff, 0xffffffff])     # SE2, SE3
        pkts += set_sh_reg(0x2e1b, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])    # RESTART_X/Y/Z, THREAD_TRACE, MISC, DISPATCH_ID, TGID, RELAUNCH, WAVE_RESTORE*
        pkts += set_sh_reg(mmCOMPUTE_USER_DATA_0, [
            in_mc & 0xffffffff, (in_mc >> 32) & 0xffffffff,
            out_mc & 0xffffffff, (out_mc >> 32) & 0xffffffff,
        ])
        # DISPATCH_DIRECT: 1 threadgroup (64 threads), COMPUTE_SHADER_EN | FORCE_START_AT_000
        pkts += [
            PACKET3_COMPUTE(PACKET3_DISPATCH_DIRECT, 3),
            1, 1, 1,
            0x00000001 | 0x00000004,
        ]
        # CS_PARTIAL_FLUSH (wait for compute wavefront to complete)
        pkts += [
            PACKET3(PACKET3_EVENT_WRITE, 0),
            0x07 | (4 << 8),
        ]
        # Flush/inv L1+L2 after compute
        pkts += acquire_mem
        # Write 32-bit fence 0xC0FFEE42 to fence_mc via CP WRITE_DATA
        pkts += [
            PACKET3(PACKET3_WRITE_DATA, 3),
            (5 << 8) | (1 << 20),  # DST_SEL(5=memory) | WR_CONFIRM
            fence_mc & 0xffffffff,
            (fence_mc >> 32) & 0xffffffff,
            0xC0FFEE42,
        ]
        while len(pkts) % 8 != 0:
            pkts.append(0xffff1000)

        # Append packets at current CP_RB0_WPTR (wrapping modulo 1024 dwords)
        wptr0 = rr(CP_RB0_WPTR)
        ring_writes = [(ring_bar0 + ((wptr0 + i) % ring_dwords) * 4, v) for i, v in enumerate(pkts)]
        stream('streambar0', ring_writes)
        hdp_sync()

        wptr1 = (wptr0 + len(pkts)) % ring_dwords
        wr(CP_RB0_WPTR, wptr1)
        rr(CP_RB0_WPTR)

        t0 = time.time()
        rptr = 0; fence_val = 0
        for _ in range(100):
            time.sleep(0.005)
            hdp_sync()
            rptr = rr(CP_RB0_RPTR)
            fence_val = rb(fence_bar0)
            if rptr == wptr1 and fence_val == 0xC0FFEE42:
                break
        dt = time.time() - t0

        hdp_sync()
        actual = [rb(out_bar0 + i*4) for i in range(n_lanes)]
        mismatches = [
            {'lane': i, 'in': hex(inputs[i]), 'expected': hex(expected[i]), 'actual': hex(actual[i])}
            for i in range(n_lanes) if actual[i] != expected[i]
        ]
        passed = (rptr == wptr1 and fence_val == 0xC0FFEE42 and len(mismatches) == 0)

        ev['shader'] = {'dwords': len(shader), 'hex': [hex(x) for x in shader], 'mcAddr': hex(shader_mc)}
        ev['dispatch'] = {
            'lanes': n_lanes,
            'wptrBefore': wptr0, 'wptrAfter': wptr1, 'rptrAfter': rptr,
            'fenceExpected': '0xc0ffee42', 'fenceActual': hex(fence_val),
            'mismatches': len(mismatches),
            'sampleLanes': [
                {'lane': i, 'in': hex(inputs[i]), 'out': hex(actual[i]), 'expected': hex(expected[i])}
                for i in (0, 1, 2, 31, 63)
            ],
            'firstMismatches': mismatches[:4],
            'seconds': dt,
            'pass': passed,
        }
        ev['post'] = {
            'GRBM_STATUS': hex(rr(GRBM_STATUS)),
            'GRBM_STATUS2': hex(rr(GRBM_STATUS2)),
        }
        ev['result'] = 'PASS_COMPUTE_SHADER' if passed else 'FAIL_COMPUTE_SHADER'
        rc = 0 if passed else 1
    except Exception as e:
        ev['result'] = 'ERROR_COMPUTE_SHADER'
        ev['error'] = str(e)
        rc = 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ev, indent=2, sort_keys=True) + '\n')
    print(json.dumps({
        'result': ev['result'],
        'output': str(OUT),
        'dispatch': ev.get('dispatch'),
        'post': ev.get('post'),
        'error': ev.get('error'),
    }, indent=2))
    return rc

if __name__ == '__main__':
    sys.exit(main())
