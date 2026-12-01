#!/usr/bin/env python3
"""Replay Polaris MC init with the missing MC training microcode injected.

The VBIOS-derived fixed sequence programs the MC sequencer and then appears to
expect a microcode payload, but the original offline extraction emitted no
MC_SEQ_SUP_PGM writes. This script keeps that card-specific sequence intact,
inserts the polaris10_mc.bin IO-debug pairs before PGM_WRITE, streams the MC
ucode at the exact PGM_WRITE point, then applies the Linux gmc_v8_0 MC/HDP
aperture programming needed for CPU BAR0 access.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

APP = '/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge'
ROOT = Path(__file__).resolve().parents[2]
SEQ = ROOT / 'amd-bridge/data/polaris10-mc-init-sequence.json'
FW = ROOT / 'amd-bridge/firmware/amdgpu/polaris10_mc.bin'
OUT = ROOT / 'evidence/gmc/mc-init-with-firmware-proof.json'

# BAR5 byte offsets, Linux mm index * 4.
MC_SEQ_SUP_CNTL = 0x28C8   # mmMC_SEQ_SUP_CNTL 0xa32
MC_SEQ_SUP_PGM = 0x28CC    # mmMC_SEQ_SUP_PGM 0xa33
MC_SEQ_IO_DEBUG_INDEX = 0x2A44  # mmMC_SEQ_IO_DEBUG_INDEX 0xa91
MC_SEQ_IO_DEBUG_DATA = 0x2A48   # mmMC_SEQ_IO_DEBUG_DATA 0xa92
MC_SEQ_MISC0 = 0x2A00
MC_SEQ_STATUS_M = 0x29F4   # mmMC_SEQ_STATUS_M 0xa7d
HDP_MEM_COHERENCY_FLUSH = 0x5480
HDP_REG_COHERENCY_FLUSH = 0x54A0  # mmHDP_REG_COHERENCY_FLUSH_CNTL 0x1528
HDP_DEBUG0_INVALIDATE = 0x2F30

REGS = {
    'mc_seq_misc0': MC_SEQ_MISC0,
    'mc_seq_sup_cntl': MC_SEQ_SUP_CNTL,
    'mc_seq_status_m': MC_SEQ_STATUS_M,
    'mc_seq_train_wakeup_cntl': 0x28E8,
    'config_memsize': 0x5428,
    'mc_vm_fb_location': 0x2024,
    'mc_shared_blackout_cntl': 0x20AC,
    'bif_fb_en': 0x5490,
    'mc_arb_ramcfg': 0x2760,
    'mc_shared_chmap': 0x2004,
    'srbm_status': 0x0E50,
    'sys_aperture_low': 0x2034,
    'sys_aperture_high': 0x2038,
    'sys_aperture_default': 0x203C,
    'hdp_misc_cntl': 0x5510,
    'hdp_host_path_cntl': 0x5554,
}


def run(args: list[str], timeout: float = 20.0) -> str:
    proc = subprocess.run([APP, *args], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f"{' '.join(args)} failed: {proc.stdout}")
    return proc.stdout


def readreg(offset: int) -> int:
    out = run(['readreg', hex(offset)], timeout=5)
    match = re.search(r'=\s*0x([0-9a-fA-F]{8})', out)
    if not match:
        raise RuntimeError(f'bad readreg output for {offset:#x}: {out}')
    return int(match.group(1), 16)


def state() -> dict[str, int]:
    return {name: readreg(offset) for name, offset in REGS.items()}


def hx(values: dict[str, int]) -> dict[str, str]:
    return {name: hex(value) for name, value in values.items()}


def le32(blob: bytes, offset: int) -> int:
    return struct.unpack_from('<I', blob, offset)[0]


def stream_writes(writes: list[tuple[int, int]], timeout: float = 30.0, raw: bool = False) -> dict[str, object]:
    fd, path = tempfile.mkstemp(prefix='vulcan-mc-fw-', suffix='.bin')
    try:
        with open(fd, 'wb', closefd=True) as file:
            file.write(b'VSW1' + struct.pack('<I', len(writes)))
            for offset, value in writes:
                file.write(struct.pack('<II', offset, value & 0xffffffff))
        start = time.monotonic()
        stdout = run(['streamregsraw' if raw else 'streamregs', path], timeout=timeout)
        return {'count': len(writes), 'seconds': time.monotonic() - start,
                'raw': raw, 'stdout_tail': stdout.strip().splitlines()[-1] if stdout.strip() else ''}
    finally:
        Path(path).unlink(missing_ok=True)


def stream_with_settles(writes: list[tuple[int, int, float, bool]]) -> list[dict[str, object]]:
    chunks: list[dict[str, object]] = []
    pending: list[tuple[int, int]] = []
    pending_raw = False

    def flush() -> None:
        nonlocal pending
        if pending:
            chunks.append(stream_writes(pending, timeout=60, raw=pending_raw))
            pending = []

    for offset, value, settle, raw in writes:
        if pending and raw != pending_raw:
            flush()
        if not pending:
            pending_raw = raw
        pending.append((offset, value))
        if settle:
            flush()
            time.sleep(settle)
    flush()
    return chunks


def build_injected_sequence(blob: bytes) -> tuple[list[tuple[int, int, float, bool]], dict[str, int]]:
    io_size = le32(blob, 32)
    io_offset = le32(blob, 36)
    ucode_size = le32(blob, 20)
    ucode_offset = le32(blob, 24)
    meta = {
        'ioDebugPairs': io_size // 8,
        'ioDebugOffset': io_offset,
        'ucodeBytes': ucode_size,
        'ucodeOffset': ucode_offset,
        'ucodeDwords': ucode_size // 4,
        'version': le32(blob, 16),
    }
    source = json.loads(SEQ.read_text())['writes']
    result: list[tuple[int, int, float, bool]] = []

    settle_after_n = {
        671: 0.010, 689: 0.010, 764: 0.010, 770: 0.010, 772: 0.010, 827: 0.010,
        835: 0.002, 836: 0.002, 845: 0.002, 846: 0.002, 855: 0.002, 856: 0.002,
        865: 0.002, 866: 0.002, 929: 0.002, 930: 0.002, 939: 0.002, 940: 0.002,
        949: 0.002, 950: 0.002, 959: 0.002, 960: 0.002,
    }

    for ent in source:
        n = int(ent['n'])
        result.append((int(ent['byte_offset']), int(ent['value']), settle_after_n.get(n, 0.0), False))

        # Linux writes the MC firmware's IO debug pairs before RESET_PC/PGM_WRITE.
        # The VBIOS flow reaches that point at n=764; n=765/766 are 8/16.
        if n == 764:
            for i in range(io_size // 8):
                result.append((MC_SEQ_IO_DEBUG_INDEX, le32(blob, io_offset + i * 8), 0.0, False))
                result.append((MC_SEQ_IO_DEBUG_DATA, le32(blob, io_offset + i * 8 + 4), 0.0, False))

        # n=766 is MC_SEQ_SUP_CNTL=PGM_WRITE. Linux now streams the ucode into
        # MC_SEQ_SUP_PGM and then exits program mode through RESET_PC/SW_WAKE/RUN.
        if n == 766:
            for offset in range(0, ucode_size, 4):
                result.append((MC_SEQ_SUP_PGM, le32(blob, ucode_offset + offset), 0.0, True))
            result.append((MC_SEQ_SUP_CNTL, 0x8, 0.0, False))
            result.append((MC_SEQ_SUP_CNTL, 0x4, 0.0, False))
            result.append((MC_SEQ_SUP_CNTL, 0x1, 0.050, False))

    return result, meta


def linux_mc_program_writes() -> list[tuple[int, int]]:
    writes: list[tuple[int, int]] = []
    # gmc_v8_0_mc_program: initialize the 32 HDP surface groups. Linux mm values
    # are dword indices; this host interface takes byte offsets.
    for i in range(32):
        j = i * 6
        for mm_index in range(0xB05 + j, 0xB0A + j):
            writes.append((mm_index * 4, 0))
    writes.append((HDP_REG_COHERENCY_FLUSH, 0))

    # Quiesce VGA scanout access as Linux does when CRTCs exist.
    vga_hdp = readreg(0xCA * 4)
    vga_render = readreg(0xC0 * 4)
    writes.append((0xCA * 4, vga_hdp | 0x10))
    writes.append((0xC0 * 4, vga_render & ~0x30000))

    # Full Polaris10 VRAM MC aperture represented by FB_LOCATION f400-f4ff.
    vram_start = 0xF400000000
    vram_end = 0xF4FFFFFFFF
    scratch = vram_start + 0x400000
    writes.extend([
        (0x2034, vram_start >> 12),
        (0x2038, vram_end >> 12),
        (0x203C, scratch >> 12),
        (0x2030, 0),          # MC_VM_AGP_BASE
        (0x2028, 0x0FFFFFFF), # MC_VM_AGP_TOP
        (0x202C, 0x0FFFFFFF), # MC_VM_AGP_BOT
        (0x5490, 0x3),        # BIF_FB_EN read+write
    ])

    hdp_misc = readreg(0x1544 * 4)
    writes.append((0x1544 * 4, hdp_misc & ~1))
    return writes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-linux-mc-program', action='store_true')
    args = parser.parse_args()

    evidence: dict[str, object] = {
        'schema': 'vulcan.mc-init-with-firmware-proof.v1',
        'created': datetime.now(timezone.utc).isoformat(),
        'script': Path(__file__).name,
        'sequence': str(SEQ),
        'firmware': str(FW),
        'result': 'INCOMPLETE',
    }
    rc = 1
    try:
        evidence['pre'] = hx(state())
        blob = FW.read_bytes()
        injected, meta = build_injected_sequence(blob)
        evidence['firmwareHeader'] = {key: hex(value) if isinstance(value, int) else value
                                      for key, value in meta.items()}
        evidence['injectedWriteCount'] = len(injected)
        started = time.monotonic()
        chunks = stream_with_settles(injected)
        evidence['sequenceStream'] = {
            'seconds': time.monotonic() - started,
            'chunkCount': len(chunks),
            'writes': sum(int(chunk['count']) for chunk in chunks),
            'tail': chunks[-1]['stdout_tail'] if chunks else '',
        }

        deadline = time.monotonic() + 5.0
        polls = 0
        while time.monotonic() < deadline:
            polls += 1
            current = state()
            if current['mc_seq_misc0'] & 0x80:
                break
            time.sleep(0.01)
        evidence['trainingPolls'] = polls
        evidence['postSequence'] = hx(current)

        if not args.skip_linux_mc_program:
            mc_writes = linux_mc_program_writes()
            evidence['linuxMcProgram'] = stream_writes(mc_writes)
            hdp_host_path = readreg(0x1555 * 4)
            # Linux writes the read value back to HDP_HOST_PATH_CNTL.
            run(['writereg', hex(0x1555 * 4), hex(hdp_host_path)], timeout=5)
            evidence['hdpHostPathRewrite'] = hex(hdp_host_path)

        # Explicit HDP memory flush/invalidate after all programming.
        run(['writereg', hex(HDP_MEM_COHERENCY_FLUSH), '1'], timeout=5)
        readreg(HDP_MEM_COHERENCY_FLUSH)
        run(['writereg', hex(HDP_DEBUG0_INVALIDATE), '1'], timeout=5)
        readreg(HDP_DEBUG0_INVALIDATE)

        post = state()
        evidence['post'] = hx(post)
        mem_mb = post['config_memsize'] & 0xffff
        gates = {
            'trainedBit': bool(post['mc_seq_misc0'] & 0x80),
            'memsizeMb': mem_mb,
            'memsizeValid': mem_mb >= 128,
            'fbBaseNonzero': bool(post['mc_vm_fb_location'] & 0xffff),
            'bifFbEnabled': (post['bif_fb_en'] & 3) == 3,
            'blackoutClear': (post['mc_shared_blackout_cntl'] & 1) == 0,
            'supRunning': bool(post['mc_seq_sup_cntl'] & 1),
        }
        evidence['gates'] = gates
        passed = all(bool(value) for key, value in gates.items() if key != 'memsizeMb')
        evidence['result'] = 'PASS_MC_INIT_WITH_FIRMWARE' if passed else 'FAIL_MC_INIT_WITH_FIRMWARE'
        rc = 0 if passed else 1
    except Exception as exc:
        evidence['result'] = 'FAIL_MC_INIT_WITH_FIRMWARE'
        evidence['error'] = str(exc)
        try:
            evidence['failureState'] = hx(state())
        except Exception:
            pass
        rc = 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(evidence, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'result': evidence['result'], 'output': str(OUT),
                      'gates': evidence.get('gates'), 'error': evidence.get('error')}, indent=2))
    return rc


if __name__ == '__main__':
    sys.exit(main())
