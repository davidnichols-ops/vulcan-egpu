#!/usr/bin/env python3
"""Prove the Linux gfx_v8_0 selective GRBM/SRBM soft-reset sequence on Polaris.

This intentionally uses the current dirty CP/GFX state as the reset input. It
halts CP parsing/prefetch first, performs the Linux-style selective reset, and
validates that CP/GFX busy state settles. It does not install additional ring
canaries: CP_RB0_WPTR manipulation can itself activate the CP, so this script
is a recovery/settle proof rather than a mutation loop.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

APP = "/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge"
DEFAULT_OUTDIR = (Path(__file__).resolve().parents[2] / 'evidence/reset')

# Byte offsets in BAR5.
CP_ME_CNTL = 0x86D8
CP_MEC_CNTL = 0x8234
GMCON_DEBUG = 0x357C  # mmGMCON_DEBUG 0xd5f * 4
GRBM_SOFT_RESET = 0x8020
SRBM_SOFT_RESET = 0x0E60
GRBM_STATUS = 0x8010
GRBM_STATUS2 = 0x8008
SRBM_STATUS = 0x0E50
CP_RB0_WPTR = 0xC114

CP_ME_HALT_MASK = 0x15000000  # CE_HALT | PFP_HALT | ME_HALT
CP_MEC_HALT_MASK = 0x50000000  # MEC_ME1_HALT | MEC_ME2_HALT
GMCON_GFX_STALL_CLEAR = 0x00000003

SOFT_RESET_CP = 0x00000001
SOFT_RESET_RLC = 0x00000004
SOFT_RESET_GFX = 0x00010000
SOFT_RESET_CPF = 0x00020000
SOFT_RESET_CPC = 0x00040000
SOFT_RESET_CPG = 0x00080000
SOFT_RESET_SRBM_GRBM = 0x00000100
SOFT_RESET_SRBM_SEM = 0x00008000

GRBM_BUSY_MASK = (
    0x02000000  # PA_BUSY
    | 0x01000000  # SC_BUSY
    | 0x00800000  # BCI_BUSY
    | 0x00100000  # SX_BUSY
    | 0x00004000  # TA_BUSY
    | 0x00020000  # VGT_BUSY
    | 0x04000000  # DB_BUSY
    | 0x40000000  # CB_BUSY
    | 0x00008000  # GDS_BUSY
    | 0x00400000  # SPI_BUSY
    | 0x00080000  # IA_BUSY
    | 0x00040000  # IA_BUSY_NO_DMA
    | 0x20000000  # CP_BUSY
    | 0x10000000  # CP_COHERENCY_BUSY
)
GRBM_STATUS2_RLC_BUSY = 0x01000000
GRBM_STATUS2_CPF_BUSY = 0x10000000
GRBM_STATUS2_CPC_BUSY = 0x20000000
GRBM_STATUS2_CPG_BUSY = 0x40000000
SRBM_STATUS_GRBM_RQ_PENDING = 0x00000020
SRBM_STATUS_SEM_BUSY = 0x00004000

GRBM_GUI_ACTIVE = 0x80000000
GRBM_CP_BUSY = 0x20000000
GRBM_CP_COHERENCY_BUSY = 0x10000000


@dataclass
class EngineState:
    grbm_status: int
    grbm_status2: int
    srbm_status: int
    cp_me_cntl: int
    cp_mec_cntl: int
    gmcon_debug: int
    grbm_soft_reset: int
    srbm_soft_reset: int
    cp_rb0_wptr: int


def run_host(args: list[str]) -> str:
    result = subprocess.run(
        [APP, *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"host command failed ({result.returncode}): {' '.join(args)}\n{result.stdout}")
    return result.stdout


def readreg(offset: int) -> int:
    output = run_host(["readreg", hex(offset)])
    match = re.search(r"=\s*0x([0-9a-fA-F]{8})", output)
    if not match:
        raise RuntimeError(f"could not parse readreg output for {offset:#x}: {output}")
    return int(match.group(1), 16)


def writereg(offset: int, value: int) -> dict[str, int | str]:
    output = run_host(["writereg", hex(offset), hex(value)])
    match = re.search(
        r"old=0x([0-9a-fA-F]{8}).*wrote=0x([0-9a-fA-F]{8}).*readback=0x([0-9a-fA-F]{8})",
        output,
    )
    if not match:
        raise RuntimeError(f"could not parse writereg output for {offset:#x}: {output}")
    return {
        "offset": hex(offset),
        "value": hex(value),
        "before": int(match.group(1), 16),
        "readback": int(match.group(3), 16),
        "output": output.strip(),
    }


def read_state() -> EngineState:
    return EngineState(
        grbm_status=readreg(GRBM_STATUS),
        grbm_status2=readreg(GRBM_STATUS2),
        srbm_status=readreg(SRBM_STATUS),
        cp_me_cntl=readreg(CP_ME_CNTL),
        cp_mec_cntl=readreg(CP_MEC_CNTL),
        gmcon_debug=readreg(GMCON_DEBUG),
        grbm_soft_reset=readreg(GRBM_SOFT_RESET),
        srbm_soft_reset=readreg(SRBM_SOFT_RESET),
        cp_rb0_wptr=readreg(CP_RB0_WPTR),
    )


def compute_reset_masks(state: EngineState) -> tuple[int, int, list[str]]:
    grbm_reset = 0
    srbm_reset = 0
    reasons: list[str] = []

    if state.grbm_status & GRBM_BUSY_MASK:
        grbm_reset |= SOFT_RESET_CP | SOFT_RESET_GFX
        srbm_reset |= SOFT_RESET_SRBM_GRBM
        reasons.append("GRBM_STATUS busy bits present; reset CP+GFX and GRBM")

    if state.grbm_status2 & GRBM_STATUS2_RLC_BUSY:
        grbm_reset |= SOFT_RESET_RLC
        reasons.append("RLC_BUSY present; reset RLC")

    if state.grbm_status2 & (
        GRBM_STATUS2_CPF_BUSY | GRBM_STATUS2_CPC_BUSY | GRBM_STATUS2_CPG_BUSY
    ):
        grbm_reset |= SOFT_RESET_CPF | SOFT_RESET_CPC | SOFT_RESET_CPG
        srbm_reset |= SOFT_RESET_SRBM_GRBM
        reasons.append("CPF/CPC/CPG busy present; reset CP front/end blocks")

    if state.srbm_status & SRBM_STATUS_GRBM_RQ_PENDING:
        srbm_reset |= SOFT_RESET_SRBM_GRBM
        reasons.append("SRBM GRBM request pending; reset GRBM")

    if state.srbm_status & SRBM_STATUS_SEM_BUSY:
        srbm_reset |= SOFT_RESET_SRBM_SEM
        reasons.append("SRBM SEM busy; reset semaphore block")

    return grbm_reset, srbm_reset, reasons


def busy_decode(state: EngineState) -> dict[str, bool]:
    return {
        "gui_active": bool(state.grbm_status & GRBM_GUI_ACTIVE),
        "cp_busy": bool(state.grbm_status & GRBM_CP_BUSY),
        "cp_coherency_busy": bool(state.grbm_status & GRBM_CP_COHERENCY_BUSY),
        "grbm_busy_any": bool(state.grbm_status & GRBM_BUSY_MASK),
        "rlc_busy": bool(state.grbm_status2 & GRBM_STATUS2_RLC_BUSY),
        "cpf_busy": bool(state.grbm_status2 & GRBM_STATUS2_CPF_BUSY),
        "cpc_busy": bool(state.grbm_status2 & GRBM_STATUS2_CPC_BUSY),
        "cpg_busy": bool(state.grbm_status2 & GRBM_STATUS2_CPG_BUSY),
        "srbm_grbm_rq_pending": bool(state.srbm_status & SRBM_STATUS_GRBM_RQ_PENDING),
        "srbm_sem_busy": bool(state.srbm_status & SRBM_STATUS_SEM_BUSY),
    }


def main() -> int:
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTDIR
    outdir.mkdir(parents=True, exist_ok=True)
    operations: list[dict[str, int | str]] = []
    started = datetime.now(timezone.utc).isoformat()

    pre = read_state()
    grbm_reset, srbm_reset, reasons = compute_reset_masks(pre)
    evidence: dict[str, object] = {
        "created": started,
        "script": Path(__file__).name,
        "pre": asdict(pre),
        "pre_decode": busy_decode(pre),
        "computed_grbm_reset": hex(grbm_reset),
        "computed_srbm_reset": hex(srbm_reset),
        "reasons": reasons,
        "operations": operations,
    }

    if not (grbm_reset or srbm_reset):
        evidence["result"] = "SKIP_NO_RESET_NEEDED"
        path = outdir / "grbm-soft-reset-evidence.json"
        path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        print(f"GRBM_SOFT_RESET_SKIP no reset needed; evidence={path}")
        return 0

    try:
        # Linux pre-reset: halt CP GFX and compute parsing/prefetch. These bits
        # are already set in the current Polaris power-on state, but write them
        # explicitly because the Linux sequence does not rely on reset defaults.
        operations.append(writereg(CP_ME_CNTL, pre.cp_me_cntl | CP_ME_HALT_MASK))
        operations.append(writereg(CP_MEC_CNTL, pre.cp_mec_cntl | CP_MEC_HALT_MASK))

        # Stall and clear GFX before asserting block resets.
        operations.append(writereg(GMCON_DEBUG, pre.gmcon_debug | GMCON_GFX_STALL_CLEAR))
        time.sleep(0.001)

        if grbm_reset:
            asserted = pre.grbm_soft_reset | grbm_reset
            operations.append(writereg(GRBM_SOFT_RESET, asserted))
            time.sleep(0.001)
            operations.append(writereg(GRBM_SOFT_RESET, asserted & ~grbm_reset))

        if srbm_reset:
            asserted = pre.srbm_soft_reset | srbm_reset
            operations.append(writereg(SRBM_SOFT_RESET, asserted))
            time.sleep(0.001)
            operations.append(writereg(SRBM_SOFT_RESET, asserted & ~srbm_reset))

        # Unstall GFX, then give the engine time to settle. Do not re-enable CP
        # parsing here: unlike Linux post-reset, no validated CP rings exist yet.
        operations.append(writereg(GMCON_DEBUG, pre.gmcon_debug & ~GMCON_GFX_STALL_CLEAR))
        time.sleep(0.005)
    except Exception as exc:
        evidence["result"] = "ERROR"
        evidence["error"] = str(exc)
        path = outdir / "grbm-soft-reset-evidence.json"
        path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        print(f"GRBM_SOFT_RESET_ERROR {exc}; evidence={path}")
        return 1

    post = read_state()
    deadline = time.monotonic() + 0.25
    while time.monotonic() < deadline and (
        post.grbm_status & (GRBM_BUSY_MASK | GRBM_GUI_ACTIVE)
        or post.grbm_status2 & (GRBM_STATUS2_CPF_BUSY | GRBM_STATUS2_CPC_BUSY | GRBM_STATUS2_CPG_BUSY | GRBM_STATUS2_RLC_BUSY)
    ):
        time.sleep(0.01)
        post = read_state()

    post_decode = busy_decode(post)
    checks = {
        "grbm_soft_reset_clear": post.grbm_soft_reset == 0,
        "srbm_soft_reset_clear": post.srbm_soft_reset == 0,
        "cp_busy_clear": not post_decode["cp_busy"],
        "cp_coherency_clear": not post_decode["cp_coherency_busy"],
        "gui_active_clear": not post_decode["gui_active"],
        "cpf_busy_clear": not post_decode["cpf_busy"],
        "cpc_busy_clear": not post_decode["cpc_busy"],
        "cpg_busy_clear": not post_decode["cpg_busy"],
        "rlc_busy_clear": not post_decode["rlc_busy"],
    }
    passed = all(checks.values())

    evidence.update(
        {
            "post": asdict(post),
            "post_decode": post_decode,
            "checks": checks,
            "cp_rb0_wptr_after": hex(post.cp_rb0_wptr),
            "cp_halt_policy": "CP parsers left halted; rings are not initialized yet",
            "result": "PASS" if passed else "FAIL",
        }
    )
    path = outdir / "grbm-soft-reset-evidence.json"
    path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")

    if passed:
        print(f"GRBM_SOFT_RESET_PASS evidence={path}")
        return 0

    failed = ",".join(name for name, ok in checks.items() if not ok)
    print(f"GRBM_SOFT_RESET_FAIL {failed}; evidence={path}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
