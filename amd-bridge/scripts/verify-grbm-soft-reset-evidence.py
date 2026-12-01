#!/usr/bin/env python3
"""Validate captured VULCAN-07 GRBM soft-reset evidence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EVIDENCE = (Path(__file__).resolve().parents[2] / 'evidence/reset/grbm-soft-reset-evidence.json')


def fail(message: str) -> int:
    print(f"GRBM_SOFT_RESET_EVIDENCE_FAIL {message}")
    return 1


def main() -> int:
    if not EVIDENCE.exists():
        return fail(f"missing {EVIDENCE}")
    data = json.loads(EVIDENCE.read_text())

    if data.get("result") != "PASS":
        return fail(f"result={data.get('result')!r}")
    if data.get("computed_grbm_reset") != "0xf0001":
        return fail(f"unexpected grbm reset mask {data.get('computed_grbm_reset')}")
    if data.get("computed_srbm_reset") != "0x100":
        return fail(f"unexpected srbm reset mask {data.get('computed_srbm_reset')}")

    pre = data.get("pre", {})
    post = data.get("post", {})
    expected_pre = {
        "grbm_status": 0xA0003028,
        "grbm_status2": 0x52000008,
    }
    expected_post = {
        "grbm_status": 0x00003028,
        "grbm_status2": 0x00000008,
        "grbm_soft_reset": 0,
        "srbm_soft_reset": 0,
        "gmcon_debug": 0,
        "cp_rb0_wptr": 0,
    }
    for key, expected in expected_pre.items():
        if pre.get(key) != expected:
            return fail(f"pre.{key}={pre.get(key)!r}, expected {expected:#x}")
    for key, expected in expected_post.items():
        if post.get(key) != expected:
            return fail(f"post.{key}={post.get(key)!r}, expected {expected:#x}")

    checks = data.get("checks", {})
    if not checks or not all(checks.values()):
        return fail(f"not all settle checks passed: {checks}")

    operations = data.get("operations", [])
    writes = [(op.get("offset"), op.get("value")) for op in operations]
    required = [
        ("0x357c", "0x3"),
        ("0x8020", "0xf0001"),
        ("0x8020", "0x0"),
        ("0xe60", "0x100"),
        ("0xe60", "0x0"),
        ("0x357c", "0x0"),
    ]
    for item in required:
        if item not in writes:
            return fail(f"missing reset write {item}")

    print("GRBM_SOFT_RESET_EVIDENCE_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
