# Controlled reset and settle validation — VULCAN-07

Date: 2026-11-26
Status: complete

## Result

VULCAN-07 is complete using the Linux `gfx_v8_0` selective GRBM/SRBM soft-reset
sequence. The live proof transitioned the GPU from a dirty CP/GFX state back to
the post-reset idle baseline:

| register | before | after |
| --- | ---: | ---: |
| `GRBM_STATUS` (`0x8010`) | `0xa0003028` | `0x00003028` |
| `GRBM_STATUS2` (`0x8008`) | `0x52000008` | `0x00000008` |
| `GRBM_SOFT_RESET` (`0x8020`) | `0x00000000` | `0x00000000` |
| `SRBM_SOFT_RESET` (`0x0e60`) | `0x00000000` | `0x00000000` |
| `GMCON_DEBUG` (`0x357c`) | `0x00000000` | `0x00000000` |
| `CP_RB0_WPTR` (`0xc114`) | `0x00000000` | `0x00000000` |

Decoded before state: `GUI_ACTIVE`, `CP_BUSY`, `CPF_BUSY`, and `CPG_BUSY`.
Decoded after state: all clear. `SRBM_STATUS` remained `0x20000c40`, matching
the card's observed baseline rather than indicating a reset failure.

Evidence:

- Live evidence: `../../evidence/reset/grbm-soft-reset-evidence.json`
- Run output: `../../evidence/reset/grbm-soft-reset-run.txt`
- Guard evidence: `../../evidence/reset/guard-grbm-soft-reset-evidence.json`
- Proof implementation: `../scripts/prove-grbm-soft-reset.py`
- Evidence validator: `../scripts/verify-grbm-soft-reset-evidence.py`

## Linux sequence reproduced

The implementation follows `gfx_v8_0_check_soft_reset`, `pre_soft_reset`,
`soft_reset`, and the reset portion of `post_soft_reset` from Linux `amdgpu`:

1. Decode `GRBM_STATUS`, `GRBM_STATUS2`, and `SRBM_STATUS` and compute reset
   masks instead of resetting unrelated blocks blindly.
2. Halt CP GFX parsing/prefetch with `CP_ME_CNTL` bits
   `CE_HALT | PFP_HALT | ME_HALT` (`0x15000000`).
3. Halt MEC parsing/prefetch with `CP_MEC_CNTL` bits
   `MEC_ME1_HALT | MEC_ME2_HALT` (`0x50000000`).
4. Set `GMCON_DEBUG` `GFX_STALL | GFX_CLEAR` (`0x3`).
5. Assert computed `GRBM_SOFT_RESET` bits.
6. Deassert those bits.
7. Assert computed `SRBM_SOFT_RESET` bits.
8. Deassert those bits.
9. Clear `GMCON_DEBUG` stall/clear bits.
10. Poll status until the engine settles.

For the observed dirty state, the computed masks were:

```text
GRBM_SOFT_RESET = 0x000f0001
  SOFT_RESET_CP  bit 0
  SOFT_RESET_GFX bit 16
  SOFT_RESET_CPF bit 17
  SOFT_RESET_CPC bit 18
  SOFT_RESET_CPG bit 19

SRBM_SOFT_RESET = 0x00000100
  SOFT_RESET_GRBM bit 8
```

The host-side proof uses separate user-client writes, so the pulse widths are
milliseconds rather than Linux's 50 µs. That is conservative for this proof:
the ordering is preserved and longer assertion does not bypass the block-reset
semantics. CP parsers are deliberately left halted after reset because no
validated CP ring exists yet.

## Vendor PCI-config reset negative result

The earlier vendor/PCI config write at config dword `0x7c` is **not** accepted
as proof of a controlled GPU reset. Its mechanics completed (`RESET_PROOF_PASS`
in the old script meant only that config-space access, polling, and bus-master
restoration completed), but the stronger expectation test failed: internal
CP/GRBM state did not reset.

Important distinction:

- config-write mechanics pass: the write can be issued and config space remains
  accessible;
- internal reset semantics fail: engine state and canary expectations do not
  change as a real reset should cause.

That negative evidence is retained under
`evidence/reset/canary-expectation-failure/`.

## Safety lesson encoded in the proof

`CP_RB0_WPTR` and ring-control registers are not benign canary registers.
Writing them before a real ring exists can activate CP/GFX busy state. The
VULCAN-07 proof therefore does not install fresh ring canaries. It uses the
already-dirty engine state as the reset input and validates settle behavior.

Until VULCAN-11 creates a validated DMA-backed ring:

- do not write CP ring base/size/wptr/rptr as “tests”;
- leave `CP_ME_CNTL` and `CP_MEC_CNTL` halt bits set after reset;
- treat `GRBM_STATUS=0x00003028` and `GRBM_STATUS2=0x00000008` as the current
  clean idle baseline for this card.

## Boundary

This proves controlled selective reset and settle validation only. It does not
initialize GMC, memory, SMU, RLC, CP firmware, or a command ring. The next
milestone remains VULCAN-08: initialize GMC/memory controller and prove VRAM
aperture read/write.
