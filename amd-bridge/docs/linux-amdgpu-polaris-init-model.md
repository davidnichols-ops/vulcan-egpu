# Linux AMDGPU Polaris10 Initialization Reference Model

This document is the human-readable companion to
`amd-bridge/reference/polaris-init-model.json`. It maps the Linux v6.6
`amdgpu` initialization path for the exact VULCAN card: PCI `1002:67df`,
revision `0xcf`, Polaris10, GFX IP 8.1, 36 CUs, 4 GiB Hynix GDDR5.

The model is a dependency map. It is **not** a blind register-replay script.
Linux has object lifetime, memory management, interrupt, reset, and power
state machinery that must be translated into explicit DriverKit design.

## Register conventions

Linux `mm*` values are dword register indices. BAR5 byte offset is
`index * 4`. Example: `mmGRBM_STATUS` is index `0x2004`, byte offset
`0x8010`.

SMC `ix*` values are **not** normal MMIO indices. They are SMC indirect
indices accessed through `SMC_IND_INDEX_11` / `SMC_IND_DATA_11`.

Linux golden-register tables are triples:

```text
register, and_mask, or_mask
if and_mask == 0xffffffff:
    new = or_mask
else on VI/Polaris:
    new = (old & ~and_mask) | or_mask
```

The last field is an OR mask, not a masked replacement value. This differs
from newer AI-family behavior and matters for entries whose OR bits extend
outside the AND mask.

## Correct top-level order

For Polaris10, `vi_set_ip_blocks()` selects these blocks in this order:

1. common VI support (`vi.c`)
2. GMC v8.1 interface, implemented by the v8 generation code (`gmc_v8_0.c`)
3. Tonga interrupt helper (`tonga_ih.c`)
4. GFX v8 (`gfx_v8_0.c`)
5. SDMA v3 (`sdma_v3_x.c`)
6. PowerPlay (`amd_powerplay.c`, `polaris10_smumgr.c`, `smu7_hwmgr.c`)
7. display, UVD, VCE — irrelevant for first compute proof

Linux performs a software-init pass, initializes common/GMC early, performs
phase-one hardware initialization for common/interrupt support, starts the
SMU, then performs phase-two hardware initialization for GFX/SDMA/power and
the multimedia blocks. The important ordering is:

```text
PCI/MMIO identity
→ static card inputs (ATOM data)
→ software objects + DMA/GTT allocations
→ common + GMC memory controller
→ optional interrupt block
→ SMU firmware boot
→ SMU loads RLC/CP/SDMA firmware
→ GFX/RLC/CP ring bring-up
→ compute queues and shaders
```

## Phase details

### P0 — PCI, MMIO and observability

Already implemented in VULCAN. The DriverKit service can read/write BAR5,
perform masked writes, snapshot registers, and control the standard PCI
bus-master bit. Baseline evidence shows D0 power, stable x4/8 GT/s link, and
bus-master deliberately enabled.

Do not proceed if this layer regresses.

### P1 — Card-specific static inputs

Already implemented as evidence. `evidence/vbios/atom-tables.json` contains
the card's ATOM data tables. Key facts:

- GFX IP 8.1, 36 CUs
- SCLK DPM entries from 300 MHz through 1226 MHz
- MCLK entries 300/1750 MHz
- boot VDDC 900 mV, boot VDDCI 850 mV
- 4096 MiB GDDR5, Hynix H5GC4H24AJR
- MC microcode metadata is present in the ROM, but Linux still uses the
  external `polaris10_mc.bin` blob

ATOM command tables are bytecode blobs. They are inventoried but not yet
interpreted. Do not execute the x86 BIOS image.

### P2 — Software objects and DMA/GTT allocations

This is the immediate bridge into VULCAN-06. Linux creates firmware staging,
ring, MQD, doorbell, read-pointer and interrupt-ring memory before touching
the engines that consume those addresses.

For VULCAN, use `IOBufferMemoryDescriptor` + `IODMACommand` and capture:

- CPU address
- device DMA address segments
- alignment/size
- teardown behavior

No SMU/GFX start is valid until this works.

### P3 — Common and GMC memory controller

The early memory-controller path does these conceptually ordered things:

1. Apply Polaris10 GMC golden registers.
2. Initialize HDP host/coherency state.
3. Derive memory width/channel state from `MC_ARB_RAMCFG` or the fallback
   channel map.
4. Program framebuffer/system/aperture locations.
5. Disable translation while programming context apertures and fault state.
6. Run the Polaris MC microcode load sequence.
7. Re-enable framebuffer/CPU aperture access.
8. Prove VRAM access through the aperture with a benign pattern.

The MC microcode sequencer sequence captured from Linux is:

```text
clear bit 0x40 in MC_SEQ_MISC0
write IO-debug pairs via MC_SEQ_IO_DEBUG_INDEX/DATA
MC_SEQ_SUP_CNTL = 8
MC_SEQ_SUP_CNTL = 10
stream firmware dwords to MC_SEQ_SUP_PGM
MC_SEQ_SUP_CNTL = 8
MC_SEQ_SUP_CNTL = 4
MC_SEQ_SUP_CNTL = 1
poll bit 0x80 in MC_SEQ_MISC0 for training completion
```

A timeout here is terminal for the current attempt. Do not continue into SMU
or GFX when memory addressing is untrustworthy.

### P4 — Interrupt helper, optional for first execution

Linux initializes the Tonga interrupt-helper ring early. VULCAN can poll for
the first NOP and memory-write proofs. Interrupts become important for
stress, recovery, and real queueing, not for the first controlled proof.

### P5 — SMU boot and firmware loading

`amdgpu_pm_load_smu_firmware()` reaches PowerPlay `start_smu()` before the
GFX/SDMA hardware-init pass. This is deliberate: the SMU loads RLC, CP and
SDMA firmware on Polaris.

The non-protection-mode sequence is:

1. Wait for `RCU_UC_EVENTS.boot_seq_done != 0`.
2. Clear `FIRMWARE_FLAGS`.
3. Assert `SMC_SYSCON_RESET_CNTL.rst_reg`.
4. Write `SMC_IND_INDEX_11 = 0x20000`.
5. Enable `AUTO_INCREMENT_IND_11`.
6. Stream `polaris10_smc.bin` payload dwords through `SMC_IND_DATA_11`.
7. Disable auto-increment.
8. Write jump-on-start bytes `E0 00 80 40` at SMC SRAM byte address 0.
9. Clear `SMC_SYSCON_CLOCK_CNTL_0.ck_disable`.
10. Deassert reset.
11. Wait for `FIRMWARE_FLAGS.INTERRUPTS_ENABLED`.

Protected mode is a variant: upload, clear `SMU_STATUS`, start clocks/reset,
send `PPSMC_MSG_Test` with parameter `0x20000`, require `SMU_DONE` and
`SMU_PASS`, reset again, then wait for firmware interrupts-enabled state.

After boot:

1. Read the firmware header's `SoftRegisters` location from SMC SRAM.
2. Clear `UcodeLoadStatus` in soft registers.
3. Send the SMU the high/low DRAM addresses of the firmware staging area.
4. Populate a `SMU_DRAMData_TOC` describing RLC/CE/PFP/ME/MEC/JT/SDMA
   firmware images.
5. Send driver TOC DRAM addresses.
6. Send `PPSMC_MSG_LoadUcodes` with the RLC/CP/SDMA mask.
7. Poll `UcodeLoadStatus` until the requested mask is present.

The practical consequence: on Polaris10, CP and SDMA firmware are not first
manually streamed into CP registers. They are staged in memory and loaded by
the SMU.

### P6 — GFX, RLC and CP bring-up

Linux GFX hardware initialization order is:

1. Program GFX golden registers.
2. Program GFX constants/addressing/shared-memory state.
3. Stop RLC.
4. Reset RLC through `GRBM_SOFT_RESET`.
5. Initialize power-gating state.
6. Start RLC.
7. Resume KIQ.
8. Resume the legacy GFX ring.
9. Resume compute queues/KCQ.
10. Test rings.

For VULCAN, the first execution proof must be much smaller:

1. Configure one legacy GFX ring.
2. Submit NOP packets.
3. Ring the doorbell or write the write pointer as appropriate.
4. Verify the read pointer advances.
5. Submit a memory-write packet.
6. Verify a magic value appears in host DMA memory.

Only then attempt compute queues and shaders.

### P7 — Compute MQD path

The compute path uses MEC/HQD state and MQD memory. Linux initializes MQD
contents, commits MQD register ranges, activates the HQD through KIQ, maps
the MEC doorbell range, and uses EOP completion memory. This is later than
the first legacy-ring proof.

## Extracted machine-readable data

`amd-bridge/reference/polaris-init-model.json` contains:

- resolved register indices and byte offsets for 70 key registers
- SMC indirect indices
- extracted Polaris10 golden-register triples:
  - GMC: 5 entries
  - GFX specific: 17 entries
  - GFX common: 8 entries
  - SDMA: 10 entries
- phase dependencies and success/failure gates
- firmware loading contract
- explicit status of the optional real MMIO trace

## Real MMIO trace status

No real Linux MMIO trace has been captured yet. This is not currently
blocking because the next milestone is host DMA plumbing, not hardware
initialization. If MC or SMU behavior diverges, capture a Linux trace once
with this exact card and compare it to the model. Treat any trace as
evidence to understand ordering, not as a replay script.

## Immediate implementation consequences

The next implementation task is VULCAN-06: DMA allocation plumbing. After
that, do controlled reset/settle validation. Only then implement MC, SMU,
and CP in the order above.

Do not combine DMA plumbing with GPU initialization writes. That mixing is
how debugging becomes archaeology.
