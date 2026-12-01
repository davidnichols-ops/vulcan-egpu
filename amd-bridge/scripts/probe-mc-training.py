#!/usr/bin/env python3
"""Run the exact Linux polaris10 MC microcode training sequence and capture evidence.

This is deliberately a probe, not a claim of full GMC initialization. It uses
correct gmc_8_1 register indices and the vendored polaris10_mc.bin blob. It does
not invent CONFIG_MEMSIZE or FB_LOCATION values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

APP = "/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge"
FW = (Path(__file__).resolve().parents[2] / 'amd-bridge/firmware/amdgpu/polaris10_mc.bin')
OUTDIR = (Path(__file__).resolve().parents[2] / 'evidence/gmc')

# BAR5 byte offsets, from Linux gmc_8_1_d.h register indices times 4.
MC_SEQ_MISC0 = 0x2A00       # 0xa80
MC_SEQ_SUP_CNTL = 0x28C8    # 0xa32
MC_SEQ_SUP_PGM = 0x28CC     # 0xa33
MC_SEQ_IO_DEBUG_INDEX = 0x2A44  # 0xa91
MC_SEQ_IO_DEBUG_DATA = 0x2A48   # 0xa92
MC_SEQ_STATUS_M = 0x29F4    # 0xa7d
CONFIG_MEMSIZE = 0x5428     # 0x150a
MC_VM_FB_LOCATION = 0x2024  # 0x809
MC_SHARED_BLACKOUT_CNTL = 0x20AC  # 0x82b
BIF_FB_EN = 0x5490          # 0x1524
MC_ARB_RAMCFG = 0x2760      # 0x9d8
MC_SHARED_CHMAP = 0x2004    # 0x801
GRBM_STATUS = 0x8010
GRBM_STATUS2 = 0x8008
SRBM_STATUS = 0x0E50

OBSERVED_REGS = {
    "mc_seq_misc0": MC_SEQ_MISC0,
    "mc_seq_sup_cntl": MC_SEQ_SUP_CNTL,
    "mc_seq_status_m": MC_SEQ_STATUS_M,
    "mc_seq_io_debug_index": MC_SEQ_IO_DEBUG_INDEX,
    "mc_seq_io_debug_data": MC_SEQ_IO_DEBUG_DATA,
    "config_memsize": CONFIG_MEMSIZE,
    "mc_vm_fb_location": MC_VM_FB_LOCATION,
    "mc_shared_blackout_cntl": MC_SHARED_BLACKOUT_CNTL,
    "bif_fb_en": BIF_FB_EN,
    "mc_arb_ramcfg": MC_ARB_RAMCFG,
    "mc_shared_chmap": MC_SHARED_CHMAP,
    "grbm_status": GRBM_STATUS,
    "grbm_status2": GRBM_STATUS2,
    "srbm_status": SRBM_STATUS,
}


@dataclass
class McFirmware:
    size: int
    sha256: str
    ucode_size_bytes: int
    ucode_offset: int
    ucode_dwords: int
    ucode_sha256: str
    io_debug_size_bytes: int
    io_debug_offset: int
    io_debug_pairs: int
    io_debug_sha256: str


def run_host(args: list[str], timeout: float = 5.0) -> tuple[int, str]:
    result = subprocess.run(
        [APP, *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=timeout,
    )
    return result.returncode, result.stdout


def parse_read(output: str) -> int:
    match = re.search(r"=\s*0x([0-9a-fA-F]{8})", output)
    if not match:
        raise RuntimeError(f"could not parse read output: {output}")
    return int(match.group(1), 16)


def readreg(offset: int) -> int:
    rc, output = run_host(["readreg", hex(offset)])
    if rc != 0:
        raise RuntimeError(f"readreg {offset:#x} failed rc={rc}: {output}")
    return parse_read(output)


def writereg(offset: int, value: int) -> tuple[int, int]:
    rc, output = run_host(["writereg", hex(offset), hex(value)])
    if rc != 0:
        raise RuntimeError(f"writereg {offset:#x}={value:#x} failed rc={rc}: {output}")
    match = re.search(
        r"old=0x([0-9a-fA-F]{8}).*readback=0x([0-9a-fA-F]{8})",
        output,
    )
    if not match:
        raise RuntimeError(f"could not parse write output: {output}")
    return int(match.group(1), 16), int(match.group(2), 16)


def u32le(blob: bytes, offset: int) -> int:
    return struct.unpack_from("<I", blob, offset)[0]


def parse_fw() -> tuple[McFirmware, bytes, bytes]:
    blob = FW.read_bytes()
    if len(blob) < 0x40:
        raise RuntimeError(f"firmware too small: {len(blob)}")
    ucode_size = u32le(blob, 0x14)
    ucode_off = u32le(blob, 0x18)
    io_size = u32le(blob, 0x20)
    io_off = u32le(blob, 0x24)
    if ucode_size % 4 or io_size % 8:
        raise RuntimeError(f"bad firmware alignment ucode={ucode_size} io={io_size}")
    if ucode_off + ucode_size > len(blob) or io_off + io_size > len(blob):
        raise RuntimeError("firmware sections out of range")
    ucode = blob[ucode_off:ucode_off + ucode_size]
    io_debug = blob[io_off:io_off + io_size]
    meta = McFirmware(
        size=len(blob),
        sha256=hashlib.sha256(blob).hexdigest(),
        ucode_size_bytes=ucode_size,
        ucode_offset=ucode_off,
        ucode_dwords=ucode_size // 4,
        ucode_sha256=hashlib.sha256(ucode).hexdigest(),
        io_debug_size_bytes=io_size,
        io_debug_offset=io_off,
        io_debug_pairs=io_size // 8,
        io_debug_sha256=hashlib.sha256(io_debug).hexdigest(),
    )
    return meta, io_debug, ucode


def state() -> dict[str, int]:
    return {name: readreg(offset) for name, offset in OBSERVED_REGS.items()}


def hexstate(values: dict[str, int]) -> dict[str, str]:
    return {key: hex(value) for key, value in values.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="stream even if training bit is already set")
    parser.add_argument("--timeout-s", type=float, default=5.0)
    parser.add_argument("--outdir", default=str(OUTDIR))
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    meta, io_debug, ucode = parse_fw()
    pre = state()
    evidence: dict[str, object] = {
        "created": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "firmware": asdict(meta),
        "pre": hexstate(pre),
        "register_offsets": {name: hex(offset) for name, offset in OBSERVED_REGS.items()},
        "linux_sequence": [
            "clear MC_SEQ_MISC0 bit 0x40",
            "stream IO debug pairs",
            "MC_SEQ_SUP_CNTL 0x8 then 0x10",
            "stream ucode dwords to MC_SEQ_SUP_PGM",
            "MC_SEQ_SUP_CNTL 0x8 then 0x4 then 0x1",
            "poll MC_SEQ_MISC0 bit 0x80",
        ],
    }

    already_trained = bool(pre["mc_seq_misc0"] & 0x80)
    evidence["already_trained"] = already_trained
    if args.dry_run:
        evidence["result"] = "DRY_RUN"
    elif already_trained and not args.force:
        evidence["result"] = "SKIP_ALREADY_TRAINED"
    else:
        started = time.monotonic()
        write_errors: list[str] = []
        counts = {"io_debug_writes": 0, "ucode_writes": 0, "control_writes": 0}
        try:
            writereg(MC_SEQ_MISC0, pre["mc_seq_misc0"] & ~0x40)
            counts["control_writes"] += 1

            for index in range(meta.io_debug_pairs):
                reg = struct.unpack_from("<I", io_debug, index * 8)[0]
                val = struct.unpack_from("<I", io_debug, index * 8 + 4)[0]
                writereg(MC_SEQ_IO_DEBUG_INDEX, reg)
                writereg(MC_SEQ_IO_DEBUG_DATA, val)
                counts["io_debug_writes"] += 2

            writereg(MC_SEQ_SUP_CNTL, 0x8)
            writereg(MC_SEQ_SUP_CNTL, 0x10)
            counts["control_writes"] += 2

            for index in range(0, len(ucode), 4):
                writereg(MC_SEQ_SUP_PGM, struct.unpack_from("<I", ucode, index)[0])
                counts["ucode_writes"] += 1

            writereg(MC_SEQ_SUP_CNTL, 0x8)
            writereg(MC_SEQ_SUP_CNTL, 0x4)
            writereg(MC_SEQ_SUP_CNTL, 0x1)
            counts["control_writes"] += 3
        except Exception as exc:  # hardware probes must preserve partial evidence
            write_errors.append(str(exc))

        stream_seconds = time.monotonic() - started
        deadline = time.monotonic() + args.timeout_s
        polls = 0
        misc0 = readreg(MC_SEQ_MISC0)
        while time.monotonic() < deadline and not (misc0 & 0x80):
            time.sleep(0.01)
            misc0 = readreg(MC_SEQ_MISC0)
            polls += 1

        post = state()
        trained = bool(post["mc_seq_misc0"] & 0x80)
        memsize_mb = post["config_memsize"] & 0xFFFF
        evidence.update(
            {
                "stream_seconds": stream_seconds,
                "write_counts": counts,
                "training_polls": polls,
                "write_errors": write_errors,
                "post": hexstate(post),
                "trained_bit": trained,
                "config_memsize_mb": memsize_mb,
                "result": "PASS_TRAINED" if trained and memsize_mb >= 128 else (
                    "TRAINING_BIT_ONLY" if trained else "TIMEOUT_NOT_TRAINED"
                ),
            }
        )
        if write_errors:
            evidence["result"] = "WRITE_ERROR"

    path = outdir / "mc-training-probe.json"
    path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(f"MC_TRAINING_{evidence['result']} evidence={path}")
    if "post" in evidence:
        print(f"  MISC0={evidence['post']['mc_seq_misc0']} MEMSIZE={evidence['post']['config_memsize']} FB_LOC={evidence['post']['mc_vm_fb_location']}")
    return 0 if str(evidence["result"]).startswith(("PASS", "SKIP")) or evidence["result"] == "DRY_RUN" else 1


if __name__ == "__main__":
    sys.exit(main())
