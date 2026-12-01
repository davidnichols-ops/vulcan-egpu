#!/usr/bin/env python3
"""Zero-Copy Host-RAM <-> RX 470 VRAM DMA and Unified Compute over Thunderbolt.

Maps a persistent Apple DART/IOMMU coherent host-RAM buffer (allocated by
AMDRX580Driver via IOBufferMemoryDescriptor + IODMACommand::PrepareForDMA)
into the Polaris VMID0 GART page table (AMDGPU_PTE_VALID|SYSTEM|SNOOPED|R|W),
then proves:
  1. Direct userspace zero-copy mmap via IOConnectMapMemory64 (dmammaptest)
  2. SDMA0 GPU -> Mac Host RAM (SDMA_OP_WRITE + 256B VRAM->Host SDMA_OP_COPY)
  3. SDMA0 Mac Host RAM -> GPU VRAM (256B Host->VRAM SDMA_OP_COPY)
  4. GCN3 (gfx803) 64-lane compute shader reading inputs directly from Mac RAM
     and writing computed outputs directly back into Mac RAM over Thunderbolt!
"""
import json, os, re, struct, subprocess, sys, tempfile, time
from pathlib import Path

APP = '/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'evidence/engines/host-dma-zerocopy-proof.json'

# BAR5 byte offsets
SRBM_GFX_CNTL         = 0x0e44
HDP_FLUSH             = 0x5480
HDP_INVALIDATE        = 0x2f30
MC_VM_FB_LOCATION     = 0x2024
VM_INVALIDATE_REQUEST = 0x051e * 4
VM_CTX0_FAULT_STATUS  = 0x0536 * 4
VM_CTX0_FAULT_ADDR    = 0x053e * 4
GRBM_STATUS           = 0x8010
GRBM_STATUS2          = 0x8008

SDMA0_GFX_RB_RPTR     = 0xd20c
SDMA0_GFX_RB_WPTR     = 0xd210
CP_RB0_RPTR           = 0x8700
CP_RB0_WPTR           = 0xc114

# SDMA v3 opcodes
SDMA_OP_NOP             = 0
SDMA_OP_COPY            = 1
SDMA_SUBOP_COPY_LINEAR  = 0
SDMA_OP_WRITE           = 2
SDMA_SUBOP_WRITE_LINEAR = 0
SDMA_OP_FENCE           = 5

# PM4 / Compute SH regs
SH_START                         = 0x2c00
mmCOMPUTE_START_X                = 0x2e04
mmCOMPUTE_NUM_THREAD_X           = 0x2e07
mmCOMPUTE_PGM_LO                 = 0x2e0c
mmCOMPUTE_PGM_RSRC1              = 0x2e12
mmCOMPUTE_STATIC_THREAD_MGMT_SE0 = 0x2e16
mmCOMPUTE_STATIC_THREAD_MGMT_SE2 = 0x2e19
mmCOMPUTE_USER_DATA_0            = 0x2e40

PACKET3_DISPATCH_DIRECT = 0x15
PACKET3_CONTEXT_CONTROL = 0x28
PACKET3_WRITE_DATA      = 0x37
PACKET3_EVENT_WRITE     = 0x46
PACKET3_ACQUIRE_MEM     = 0x58
PACKET3_SET_SH_REG      = 0x76

# VMID0 GART PTE flags for snooped system (PCIe host) memory:
# VALID(0x1) | SYSTEM(0x2) | SNOOPED(0x4) | READABLE(0x20) | WRITEABLE(0x40)
PTE_SYSTEM_RW_SNOOP = 0x67

def PACKET3(op, n):
    return (3 << 30) | ((op & 0xff) << 8) | ((n & 0x3fff) << 16)

def PACKET3_COMPUTE(op, n):
    return PACKET3(op, n) | (1 << 1)

def set_sh_reg(reg_dw, vals):
    return [PACKET3_COMPUTE(PACKET3_SET_SH_REG, len(vals)), reg_dw - SH_START, *vals]

def run(args, timeout=30):
    r = subprocess.run([APP, *map(str, args)], text=True, capture_output=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{args[0]} failed: {r.stdout} {r.stderr}")
    return r.stdout

def rr(off): return int(run(['readreg', hex(off)]).strip().split()[-1], 16)
def wr(off, val): run(['writereg', hex(off), hex(val & 0xffffffff)])
def rb(off): return int(run(['readbar0', hex(off)]).strip().split()[-1], 16)
def rdma(off): return int(run(['dmaread', hex(off)]).strip().split()[-1], 16)
def wdma(off, val): run(['dmawrite', hex(off), hex(val & 0xffffffff)])

def stream(cmd, writes):
    fd, path = tempfile.mkstemp(prefix='vulcan-zdma-', suffix='.bin')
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

def parse_dma_segments(out):
    segs = []
    for line in out.splitlines():
        m = re.search(r'segment\d+\s+dma=(0x[0-9a-fA-F]+)\s+length=(\d+)', line)
        if m:
            segs.append((int(m.group(1), 16), int(m.group(2))))
    return segs

def sdma0_submit(ring_bar0, ring_dwords, fence_bar0, fence_mc, pkts, fence_val):
    wptr_bytes = rr(SDMA0_GFX_RB_WPTR)
    wptr_dw = (wptr_bytes // 4) % ring_dwords
    full_pkts = list(pkts) + [
        SDMA_OP_NOP,
        SDMA_OP_FENCE,
        fence_mc & 0xffffffff,
        (fence_mc >> 32) & 0xffffffff,
        fence_val,
    ]
    writes = [(ring_bar0 + ((wptr_dw + i) % ring_dwords) * 4, v) for i, v in enumerate(full_pkts)]
    stream('streambar0', writes)
    hdp_sync()
    new_wptr_bytes = ((wptr_dw + len(full_pkts)) % ring_dwords) * 4
    wr(SDMA0_GFX_RB_WPTR, new_wptr_bytes)
    t0 = time.time()
    for _ in range(100):
        time.sleep(0.005)
        hdp_sync()
        if rr(SDMA0_GFX_RB_RPTR) == new_wptr_bytes and rb(fence_bar0) == fence_val:
            return True, time.time() - t0, rr(SDMA0_GFX_RB_RPTR), rb(fence_bar0)
    return False, time.time() - t0, rr(SDMA0_GFX_RB_RPTR), rb(fence_bar0)

def main():
    ev = {'schema': 'vulcan.host-dma-zerocopy-proof.v1', 'startedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    try:
        fb_loc = rr(MC_VM_FB_LOCATION)
        vram_start = (fb_loc & 0xffff) << 24

        # 1. Allocate 64 KiB persistent coherent DART-mapped Mac Host RAM buffer
        buf_size = 65536
        alloc_out = run(['dmaalloc', str(buf_size)])
        segs = parse_dma_segments(alloc_out)
        if not segs or sum(l for _, l in segs) < buf_size:
            raise RuntimeError(f"dmaalloc returned insufficient segments: {alloc_out}")

        # Verify direct zero-copy userspace mmap into Mac Host RAM
        mmap_out = run(['dmammaptest']).strip()
        mmap_pass = 'pass=true' in mmap_out
        ev['hostDmaBuffer'] = {
            'sizeBytes': buf_size,
            'allocStdout': alloc_out.strip(),
            'segments': [{'iova': hex(a), 'length': l} for a, l in segs],
            'mmapTest': {'stdout': mmap_out, 'pass': mmap_pass},
        }

        # 2. Map every 4 KiB page of DART IOVA segment(s) into Polaris VMID0 GART
        #    at GPU VA 0x0040_0000 .. 0x0040_ffff (16 PTEs)
        gart_table_bar0 = 0x0f000000
        host_va_base = 0x00400000
        pte_writes = []
        mapped_pages = 0
        for seg_iova, seg_len in segs:
            for p_off in range(0, seg_len, 4096):
                if mapped_pages * 4096 >= buf_size:
                    break
                page_iova = seg_iova + p_off
                pte = (page_iova & 0x0000fffffffff000) | PTE_SYSTEM_RW_SNOOP
                pte_idx = (host_va_base // 4096) + mapped_pages
                pte_bar0 = gart_table_bar0 + pte_idx * 8
                pte_writes.append((pte_bar0, pte & 0xffffffff))
                pte_writes.append((pte_bar0 + 4, (pte >> 32) & 0xffffffff))
                mapped_pages += 1
        stream('streambar0', pte_writes)
        hdp_sync()
        wr(VM_INVALIDATE_REQUEST, 1)
        rr(VM_INVALIDATE_REQUEST)
        ev['gartMapping'] = {
            'gpuVaBase': hex(host_va_base),
            'mappedPages4K': mapped_pages,
            'pteFlags': hex(PTE_SYSTEM_RW_SNOOP),
            'firstIova': hex(segs[0][0]),
        }

        # Layout inside the 64 KiB host buffer (offsets from host_va_base):
        #   +0x0000: SDMA_OP_WRITE target dword (GPU -> Mac RAM)
        #   +0x1000: 256B VRAM -> Mac RAM copy destination (64 dwords)
        #   +0x2000: 256B Mac RAM -> VRAM copy source (64 dwords)
        #   +0x3000: 64-lane GCN3 compute shader INPUT array in Mac RAM
        #   +0x4000: 64-lane GCN3 compute shader OUTPUT array in Mac RAM
        sdma_ring_bar0 = 0x02000000
        sdma_ring_dw   = 1024
        sdma_fence_bar0 = 0x02010020
        sdma_fence_mc   = vram_start + sdma_fence_bar0
        vram_src_bar0  = 0x02020000
        vram_src_mc    = vram_start + vram_src_bar0
        vram_dst_bar0  = 0x02040000
        vram_dst_mc    = vram_start + vram_dst_bar0

        n_copy = 64
        vram_to_host_pat = [(0x564D0000 | (i * 0x101)) for i in range(n_copy)]
        host_to_vram_pat = [(0x4D430000 | ((i ^ 0x3A) * 0x101)) for i in range(n_copy)]

        # Seed VRAM source & clear VRAM dest
        stream('streambar0',
               [(vram_src_bar0 + i*4, v) for i, v in enumerate(vram_to_host_pat)] +
               [(vram_dst_bar0 + i*4, 0x00000000) for i in range(n_copy)])
        hdp_sync()

        # Seed Host RAM sentinels and Host->VRAM source pattern
        wdma(0x0000, 0xAAAAAAAA)
        for i in range(n_copy):
            wdma(0x1000 + i*4, 0xBBBB0000 | i)
            wdma(0x2000 + i*4, host_to_vram_pat[i])

        # 3. Test 1 & 2: Bidirectional SDMA0 DMA over Thunderbolt!
        #    - SDMA_OP_WRITE 0x5442444D ("TBDM") to Host RAM VA 0x0040_0000
        #    - SDMA_OP_COPY 256B VRAM (0xf4_0202_0000) -> Host RAM (VA 0x0040_1000)
        #    - SDMA_OP_COPY 256B Host RAM (VA 0x0040_2000) -> VRAM (0xf4_0204_0000)
        sdma_pkts = [
            # GPU -> Mac RAM write
            SDMA_OP_WRITE | (SDMA_SUBOP_WRITE_LINEAR << 8),
            host_va_base & 0xffffffff, 0,
            1, 0x5442444D,
            # VRAM -> Mac RAM 256B copy
            SDMA_OP_COPY | (SDMA_SUBOP_COPY_LINEAR << 8),
            n_copy * 4, 0,
            vram_src_mc & 0xffffffff, (vram_src_mc >> 32) & 0xffffffff,
            (host_va_base + 0x1000) & 0xffffffff, 0,
            # Mac RAM -> VRAM 256B copy
            SDMA_OP_COPY | (SDMA_SUBOP_COPY_LINEAR << 8),
            n_copy * 4, 0,
            (host_va_base + 0x2000) & 0xffffffff, 0,
            vram_dst_mc & 0xffffffff, (vram_dst_mc >> 32) & 0xffffffff,
        ]
        ok_sdma, dt_sdma, rptr_b, f_got = sdma0_submit(
            sdma_ring_bar0, sdma_ring_dw, sdma_fence_bar0, sdma_fence_mc, sdma_pkts, 0x54420001
        )
        host_magic = rdma(0x0000)
        host_copy_got = [rdma(0x1000 + i*4) for i in range(n_copy)]
        vram_copy_got = [rb(vram_dst_bar0 + i*4) for i in range(n_copy)]
        v2h_bad = [i for i in range(n_copy) if host_copy_got[i] != vram_to_host_pat[i]]
        h2v_bad = [i for i in range(n_copy) if vram_copy_got[i] != host_to_vram_pat[i]]
        sdma_pass = ok_sdma and (host_magic == 0x5442444D) and not v2h_bad and not h2v_bad

        ev['sdmaBidirectionalDma'] = {
            'fencePass': ok_sdma,
            'fenceActual': hex(f_got),
            'seconds': dt_sdma,
            'gpuWriteToHostExpected': '0x5442444d',
            'gpuWriteToHostActual': hex(host_magic),
            'vramToHostBytes': n_copy * 4,
            'vramToHostMismatches': len(v2h_bad),
            'hostToVramBytes': n_copy * 4,
            'hostToVramMismatches': len(h2v_bad),
            'pass': sdma_pass,
        }

        # 4. Test 3: GCN3 (gfx803) 64-lane compute shader operating DIRECTLY on Mac Host RAM!
        #    Reuses the verified shader already resident at VRAM 0x0220_0000 (0xf4_0220_0000).
        compute_pass = False
        if sdma_pass:
            n_lanes = 64
            cs_inputs = [(0x02000000 + i * 0x23456) & 0xffffffff for i in range(n_lanes)]
            cs_expected = [((cs_inputs[i] * 3) + (i ^ 0x56554C43)) & 0xffffffff for i in range(n_lanes)]
            for i in range(n_lanes):
                wdma(0x3000 + i*4, cs_inputs[i])
                wdma(0x4000 + i*4, 0xDEAD0000 | i)

            cp_ring_bar0 = 0x02100000
            cp_ring_dw   = 1024
            shader_mc    = vram_start + 0x02200000
            cs_fence_bar0 = 0x02230000
            cs_fence_mc   = vram_start + cs_fence_bar0
            stream('streambar0', [(cs_fence_bar0, 0x11111111)])
            hdp_sync()

            in_host_va  = host_va_base + 0x3000
            out_host_va = host_va_base + 0x4000
            rsrc1 = 2 | (1 << 6) | (0xc0 << 12) | (1 << 21)
            rsrc2 = (4 << 1) | (1 << 7)
            coher_all = (1 << 18) | (1 << 22) | (1 << 23) | (1 << 27) | (1 << 29)
            acquire_mem = [PACKET3(PACKET3_ACQUIRE_MEM, 5), coher_all, 0xffffffff, 0xff, 0, 0, 0x0000000a]

            pkts = []
            pkts += [PACKET3(PACKET3_CONTEXT_CONTROL, 1), 0x80000000, 0x80000000]
            pkts += acquire_mem
            pkts += set_sh_reg(mmCOMPUTE_START_X, [0, 0, 0])
            pkts += set_sh_reg(mmCOMPUTE_NUM_THREAD_X, [64, 1, 1])
            pkts += set_sh_reg(0x2e0a, [0, 0])
            pkts += set_sh_reg(mmCOMPUTE_PGM_LO, [(shader_mc >> 8) & 0xffffffff, (shader_mc >> 40) & 0xffffffff])
            pkts += set_sh_reg(0x2e0e, [0, 0, 0, 0])
            pkts += set_sh_reg(mmCOMPUTE_PGM_RSRC1, [rsrc1, rsrc2, 0, 0])
            pkts += set_sh_reg(mmCOMPUTE_STATIC_THREAD_MGMT_SE0, [0xffffffff, 0xffffffff, 0])
            pkts += set_sh_reg(mmCOMPUTE_STATIC_THREAD_MGMT_SE2, [0xffffffff, 0xffffffff])
            pkts += set_sh_reg(0x2e1b, [0] * 11)
            pkts += set_sh_reg(mmCOMPUTE_USER_DATA_0, [
                in_host_va & 0xffffffff, 0,
                out_host_va & 0xffffffff, 0,
            ])
            pkts += [PACKET3_COMPUTE(PACKET3_DISPATCH_DIRECT, 3), 1, 1, 1, 0x5]
            pkts += [PACKET3(PACKET3_EVENT_WRITE, 0), 0x07 | (4 << 8)]
            pkts += acquire_mem
            pkts += [
                PACKET3(PACKET3_WRITE_DATA, 3),
                (5 << 8) | (1 << 20),
                cs_fence_mc & 0xffffffff, (cs_fence_mc >> 32) & 0xffffffff,
                0x54424353,  # "TBCS"
            ]
            while len(pkts) % 8 != 0:
                pkts.append(0xffff1000)

            wptr0 = rr(CP_RB0_WPTR)
            stream('streambar0', [(cp_ring_bar0 + ((wptr0 + i) % cp_ring_dw) * 4, v) for i, v in enumerate(pkts)])
            hdp_sync()
            wptr1 = (wptr0 + len(pkts)) % cp_ring_dw
            wr(CP_RB0_WPTR, wptr1); rr(CP_RB0_WPTR)

            t0 = time.time()
            rptr = 0; cs_fence = 0
            for _ in range(100):
                time.sleep(0.005)
                hdp_sync()
                rptr = rr(CP_RB0_RPTR)
                cs_fence = rb(cs_fence_bar0)
                if rptr == wptr1 and cs_fence == 0x54424353:
                    break
            dt_cs = time.time() - t0

            cs_actual = [rdma(0x4000 + i*4) for i in range(n_lanes)]
            cs_mismatches = [
                {'lane': i, 'in': hex(cs_inputs[i]), 'expected': hex(cs_expected[i]), 'actual': hex(cs_actual[i])}
                for i in range(n_lanes) if cs_actual[i] != cs_expected[i]
            ]
            compute_pass = (rptr == wptr1 and cs_fence == 0x54424353 and not cs_mismatches)
            ev['computeOnMacHostRam'] = {
                'lanes': n_lanes,
                'inHostGpuVa': hex(in_host_va),
                'outHostGpuVa': hex(out_host_va),
                'fenceActual': hex(cs_fence),
                'mismatches': len(cs_mismatches),
                'sampleLanes': [
                    {'lane': i, 'in': hex(cs_inputs[i]), 'out': hex(cs_actual[i]), 'expected': hex(cs_expected[i])}
                    for i in (0, 1, 2, 31, 63)
                ],
                'firstMismatches': cs_mismatches[:4],
                'seconds': dt_cs,
                'pass': compute_pass,
            }

        ev['post'] = {
            'GRBM_STATUS': hex(rr(GRBM_STATUS)),
            'GRBM_STATUS2': hex(rr(GRBM_STATUS2)),
            'VM_CTX0_FAULT_STATUS': hex(rr(VM_CTX0_FAULT_STATUS)),
            'VM_CTX0_FAULT_ADDR': hex(rr(VM_CTX0_FAULT_ADDR)),
        }
        all_pass = mmap_pass and sdma_pass and compute_pass
        ev['result'] = 'PASS_HOST_DMA_ZEROCOPY' if all_pass else 'FAIL_HOST_DMA_ZEROCOPY'
        rc = 0 if all_pass else 1
    except Exception as e:
        ev['result'] = 'ERROR_HOST_DMA_ZEROCOPY'
        ev['error'] = str(e)
        rc = 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ev, indent=2, sort_keys=True) + '\n')
    print(json.dumps({
        'result': ev['result'],
        'output': str(OUT),
        'hostDmaBuffer': ev.get('hostDmaBuffer'),
        'gartMapping': ev.get('gartMapping'),
        'sdmaBidirectionalDma': ev.get('sdmaBidirectionalDma'),
        'computeOnMacHostRam': ev.get('computeOnMacHostRam'),
        'post': ev.get('post'),
        'error': ev.get('error'),
    }, indent=2))
    return rc

if __name__ == '__main__':
    sys.exit(main())
