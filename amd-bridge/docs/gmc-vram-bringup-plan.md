# VULCAN-08 plan — GMC/memory controller and VRAM aperture proof

Date: 2026-11-27
Status: active implementation plan

## Objective

Initialize enough of the Polaris10 GMC/memory-controller path to prove a real
CPU-visible VRAM write/read through the BAR0 aperture, without executing ATOM
bytecode.

Success means all of the following, with evidence:

1. `CONFIG_MEMSIZE` reports the expected 4096 MiB-class memory size.
2. `MC_SEQ_MISC0` bit `0x80` is set after MC microcode training.
3. `BIF_FB_EN` has framebuffer read/write enable bits set.
4. A dword written through BAR0 survives HDP flush/invalidate and reads back.
5. Engine status remains at the clean VULCAN-07 baseline or is recoverable
   through the validated selective soft reset.

## Hardware truth found before mutation

Read-only baseline evidence: `evidence/gmc/preinit-readonly-baseline.json`.

```text
MC_SEQ_MISC0              0x00000000
MC_SEQ_SUP_CNTL           0x00000000
CONFIG_MEMSIZE            0x00000000
MC_VM_FB_LOCATION         0x00000000
BIF_FB_EN                 0x00000000
MC_SHARED_BLACKOUT_CNTL   0x00000001
GRBM_STATUS               0x00003028  # clean baseline
GRBM_STATUS2              0x00000008
```

This is an unposted/uninitialized memory-controller state. Normal Linux boot
usually inherits substantial state from VBIOS POST; VULCAN cannot assume it.

## Reference correction

A related public Polaris eGPU implementation (`allbilly/amdgpu`) is useful as a
failure-mode reference, but its manual MC path uses several non-Linux register
indices (`MC_SEQ_SUP_CNTL=0xa2f`, IO debug `0xa29/0xa2a`). The authoritative
Linux `gmc_8_1_d.h` values for Polaris are:

```text
MC_SEQ_SUP_CNTL        index 0xa32  byte 0x28c8
MC_SEQ_SUP_PGM         index 0xa33  byte 0x28cc
MC_SEQ_IO_DEBUG_INDEX  index 0xa91  byte 0x2a44
MC_SEQ_IO_DEBUG_DATA   index 0xa92  byte 0x2a48
MC_SEQ_MISC0           index 0xa80  byte 0x2a00
```

VULCAN therefore uses the Linux header values, not the derivative project's
manual-training constants. That difference may explain some of its manual MC
training failure. Its ATOM-interpreter result is still useful evidence that the
hardware can train, but ATOM execution remains outside the VULCAN success path.

## Execution map

### Stage 0 — model and checkpoint discipline

- Keep PCIe memory decode + bus-master enabled.
- Keep CP parsers halted.
- Capture pre/post register evidence at each stage.
- Stop on the first failed gate; do not paper over a bad memory state.

### Stage 1 — exact Linux Polaris MC microcode experiment

Implement `scripts/probe-mc-training.py`:

1. Parse `firmware/amdgpu/polaris10_mc.bin` using the Linux MC firmware header:
   - `ucode_size_bytes` at `0x14`
   - `ucode_array_offset_bytes` at `0x18`
   - `io_debug_size_bytes` at `0x20`
   - `io_debug_array_offset_bytes` at `0x24`
2. Clear `MC_SEQ_MISC0` bit `0x40`.
3. Stream all IO debug index/data pairs to `MC_SEQ_IO_DEBUG_INDEX/DATA`.
4. Write `MC_SEQ_SUP_CNTL = 8`, then `0x10`.
5. Stream all microcode dwords verbatim to `MC_SEQ_SUP_PGM`.
6. Write `MC_SEQ_SUP_CNTL = 8`, then `4`, then `1`.
7. Poll `MC_SEQ_MISC0` bit `0x80` for training completion.
8. Capture `CONFIG_MEMSIZE`, `MC_VM_FB_LOCATION`, `MC_SEQ_STATUS_M`,
   `MC_SHARED_BLACKOUT_CNTL`, and sequencer state.

This first experiment intentionally does **not** invent memory sizing or FB
location values. It answers whether Linux microcode plus current reset/default
straps is sufficient.

### Stage 2 — aperture programming if training passes

Implement Linux `gmc_v8_0_mc_program` semantics, adapted only where the
unposted baseline makes inheritance impossible:

- apply Polaris10 GMC golden registers;
- clear HDP scanout/invalidate state;
- derive memory size and width from hardware if valid, otherwise use the ATOM
  static fact of 4096 MiB GDDR5 as an explicit input rather than a hidden guess;
- program `MC_VM_FB_LOCATION` only after deciding the correct internal MC VRAM
  base from post-training state;
- program `MC_VM_SYSTEM_APERTURE_LOW/HIGH/DEFAULT`;
- program AGP aperture registers even though AGP/GART is not required for the
  first BAR0 proof;
- clear MC blackout using the Linux `mc_resume` semantics;
- set `BIF_FB_EN` read+write bits;
- flush/invalidate HDP around VRAM access.

### Stage 3 — BAR0 proof

The current DEXT already has a BAR0 read selector but no BAR0 write selector.
After the MC experiment, implement one DEXT update that adds:

- bounded aligned BAR0 write;
- ideally a small BAR0 read/modify/restore proof command;
- optionally batch MMIO writes if repeated firmware streaming becomes a
  development bottleneck.

Then prove several offsets inside the 256 MiB BAR0 window. Do not use offset 0
or low memory blindly; use a small nonzero offset such as `0x2000`, capture the
original value, write a unique pattern, flush/invalidate HDP, verify, and
restore. Restoration is best-effort because uninitialized memory contents are
not meaningful yet.

### Stage 4 — if training fails

Failure will be evidence, not a cue for random writes. Inspect:

- whether `MC_SEQ_MISC0` changed at all;
- IO debug readback state;
- memory type bits;
- `MC_SEQ_STATUS_M` power/command-ready bits;
- whether blackout/clock/power state blocks sequencer execution;
- exact ATOM static data in `MC_InitParameter` and `VRAM_Info`.

Only then consider the minimum card-specific static initialization writes from
ATOM data tables. ATOM bytecode execution remains out of scope. If static data
is insufficient, the honest result will be that manual bare-metal MC training
needs a register-level reconstruction of the ATOM init path, and that becomes a
separate milestone rather than hidden ATOM execution.

## Risks and boundaries

- MC sequencer writes can hang the GPU or PCIe endpoint. The validated GRBM
  soft reset does not necessarily reset the memory controller.
- `CONFIG_MEMSIZE` and `MC_VM_FB_LOCATION` must not be treated as cosmetic
  registers; inventing them can create a false positive where BAR0 accesses
  decode but do not reach real GDDR.
- BAR0 immediate readback can be a posted-write latch. Proof requires an HDP
  flush/invalidate cycle before final read.
- VRAM proof is not GART/GPUVM proof. GPUVM page tables are needed later for
  host-memory command rings, but not for this milestone's CPU BAR0 aperture
  proof.
