# VULCAN-10 GPUVM / GART validation

Date: 2026-11-27

## Result

Polaris GPUVM/GART infrastructure is programmed and validated at the register and page-table-storage level. This is intentionally scoped as infrastructure only: no translated DMA proof is claimed because no CP/SDMA engine is active yet.

## Layout

Hardware decoding used the Linux `gmc_v8_0` interpretation of `MC_VM_FB_LOCATION`:

- `MC_VM_FB_LOCATION = 0xf4fff400`
- VRAM MC base: `0xf400000000`
- visible FB MC range: `0xf400000000..0xf4ffffffff` (256 MiB)
- GART VA range: `0x00000000..0x0fffffff` (256 MiB)
- VMID0 page table BAR0 offset: `0x0f000000`
- VMID0 page table MC address: `0xf40f000000`
- table size: 512 KiB / 65536 PTEs

## What was validated

1. Added `streambar0`, a persistent-user-client BAR0 streaming command.
2. Zeroed the full 512 KiB VRAM-backed VMID0 page table in ~2.6 s.
3. Verified zero samples at table start/middle/end through BAR0.
4. Wrote an explicit test PTE for GPU VA `0x100000` targeting VRAM MC `0xf400200000`:
   - encoded PTE `0xf400200077`
   - BAR0 readback matched exactly
5. Programmed system aperture, AGP aperture placeholders, L1/L2 TLB control, VMID0 context state, VMID1-15 base pointers, and invalidation state following `gmc_v8_0_gart_enable`.
6. Verified register readbacks, accounting for self-clearing invalidation registers and implemented AGP field width.
7. Re-ran SMC telemetry and BAR0 aperture proof after GPUVM programming; both passed.

## Important corrections discovered

- `MC_VM_SYSTEM_APERTURE_*` indexes are `0x80d/0x80e/0x80f`, not `0x80a/0x80b/0x80c`; `0x80a/0x80b/0x80c` are AGP top/bottom/base.
- `VM_L2_CNTL2` and `VM_INVALIDATE_REQUEST` contain self-clearing invalidation trigger bits, so zero readback after writing is expected.
- AGP aperture readback is limited by implemented field width; `0x0fffffff` reads back as `0x0003ffff`.
- The `neural.py` comment showing FB base `0xf4000000` is misleading for this value. Linux shifts the low 16-bit field left by 24, so `0xf400` becomes `0xf400000000` in the 40-bit MC address space.

## Evidence

- `evidence/gmc/gart-vm-proof.json`
- `evidence/gmc/guard-gart-vm-evidence.json`
- `evidence/gmc/post-gart-bar0-vram-proof.json`
- `evidence/smc/smc-telemetry-proof.json`

## Remaining dependency

End-to-end translation requires a GPU engine. The next chronological step is VULCAN-11: stage RLC/CP/SDMA/MEC firmware in GPU-visible memory and use `PPSMC_MSG_LoadUcodes`; successful SMC-mediated firmware loading will be the first practical proof that GPU-side consumers can use the memory infrastructure.
