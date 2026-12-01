# Polaris10 VBIOS ATOM inventory

Generated from `amd-bridge/vbios.bin` by `amd-bridge/scripts/parse-vbios-atom.py`.
The machine-readable output is `evidence/vbios/atom-tables.json`.

## ROM container

- ROM file size: 65,536 bytes
- ROM SHA-256: `4a681cecf8e8b872e94b1bb3d2858c053825f97095f4dda266ecc9398952ef38`
- PCI ID in PCIR: `1002:67df`
- Legacy PCIR image length: 59,392 bytes
- Legacy image checksum: valid
- ROM header pointer: `0x48 -> 0x23a`; `ATOM` signature is present
- Master command table: `0x981c`, 166 bytes, format/content revision 1.1
- Master data table: `0x98c2`, 74 bytes, format/content revision 1.1
- Board string: `D00003 Polaris10 PRO A1 GDDR5 128Mx32 4GB 300e/300m`
- ATOM version string: `ATOMBIOSBK-AMD VER015.050.000.000.000000`
- Memory/part string evidence: XFX configuration, Hynix GDDR5, `1226E/1750M`

The trailing 6 KiB beginning at `0xe800` is a GOP/UEFI fragment (`GOP AMD REV:
x.x.x.x.x`), not a second independently parseable ATOM image.  The legacy image
contains the ATOM tables needed here.

## Command-table inventory relevant to memory/power

The parser inventories command tables but deliberately does **not** interpret
ATOM bytecode.  Important entries present in this ROM:

| command table | offset | size | revision |
|---|---:|---:|---|
| `ASIC_Init` | `0xab32` | 135 | 1.2 |
| `MemoryControllerInit` | `0xacca` | 267 | 1.1 |
| `MemoryParamAdjust` | `0xc962` | 26 | 1.1 |
| `SetEngineClock` | `0xaed6` | 428 | 1.2 |
| `SetMemoryClock` | `0xb082` | 290 | 2.1 |
| `ResetMemoryDLL` | `0xb7ec` | 7 | 1.1 |
| `ResetMemoryDevice` | `0xb7f4` | 138 | 1.1 |
| `MemoryPLLInit` | `0xd0f2` | 49 | 1.3 |
| `MemoryDeviceInit` | `0xbbb6` | 82 | 1.1 |
| `ClockSource` | `0xb87e` | 823 | 1.1 |
| `MC_SEQ_Control` | `0xdd16` | 393 | 1.1 |
| `Gfx_Init` | `0xce0e` | 7 | 2.1 |
| `DynamicMemorySettings` | `0xce16` | 336 | 2.1 |
| `MemoryTraining` | `0xcf66` | 256 | 1.2 |
| `SetVoltage` | `0xd134` | 272 | 1.4 |
| `GetSMUClockInfo` | `0xc21c` | 128 | 2.1 |

`SMC_Init` is absent.  That is consistent with the Polaris/Linux model: SMU
bring-up is driven by external SMC firmware plus direct register programming,
not by the legacy `SMC_Init` ATOM command table.

## Data-table inventory relevant to initialization

| data table | offset | size | revision | meaning for VULCAN |
|---|---:|---:|---|---|
| `FirmwareInfo` | `0x99f0` | 108 | 2.2 | boot clocks, reference clocks, boot voltages |
| `SMU_Info` | `0xaaa4` | 56 | 2.1 | SMU version and PLL/VCO clock ranges |
| `VRAM_UsageByFirmware` | `0x9bba` | 12 | 1.5 | firmware/driver VRAM scratch sizing metadata |
| `GFX_Info` | `0x9c8e` | 12 | 2.1 | GFX IP version and CU topology |
| `PowerPlayInfo` | `0x9c9a` | 812 | 7.1 | Polaris PPTable v1 clock/voltage/power data |
| `MC_InitParameter` | `0xa124` | 724 | 2.1 | MC register-init array and embedded-ucode metadata |
| `VRAM_Info` | `0xa476` | 1122 | 2.2 | memory module, MC patch/init blocks, PHY/remap data |
| `ASIC_ProfilingInfo` | `0xa8d8` | 268 | 3.6 | AVFS/voltage profiling data |
| `VoltageObjectInfo` | `0xa9e4` | 28 | 3.1 | voltage regulator object description |

`MemoryTrainingInfo` and `PowerSourceInfo` data-table slots are absent.  The
`MemoryTraining` command table is present despite the separate data-table slot
being empty.

## Decoded memory facts

`VRAM_Info` is format/content revision 2.2 and contains one VRAM module:

- memory size: 4096 MiB
- memory type: GDDR5 (`0x50`)
- vendor: Hynix (vendor code 6, revision 6)
- part number: `H5GC4H24AJR`
- external memory ID: 0
- module size field: 56 bytes
- `channel_map_cfg`: `0x76541032`
- `bank_map_cfg`: `0x00076543`
- `mc_ram_cfg`: `0x6062`
- enabled-channel mask raw value: `0xff`
- memory-clock patch table: table-relative `0x5b`, 42 bytes of packed register indices, 52-byte data blocks
- per-tile MC adjust table: table-relative `0x2fd`
- DRAM data remap table: table-relative `0x32b`; four 34-byte tile entries exactly fill through the MC PHY init table
- MC PHY init table: table-relative `0x3b3`, 75 bytes of packed register indices, 92-byte data blocks
- MC PHY tile count: 4

Do not interpret raw `ucChannelNum`/`ucChannelWidth` bytes as literal channel
counts or bit widths without the ATOM encoding constants; they are preserved in
JSON as raw values.

`MC_InitParameter` revision 2.1 decodes as:

- MCU code version: `0x00b4d610`
- MCU ROM start field: `0x00038000`
- MCU code length: 8089
- MC register init table offset: table-relative `0x14`
- first MC register writes include indices `0xcdc`, `0xcd5`, `0xcd4`, `0xb00`, `0xbd3`, `0x9ed`, `0x992`, `0x994`

The MCU ROM start field is outside this 64 KiB ROM image when treated as a flat
file offset.  Linux Polaris uses the external `polaris10_mc.bin` firmware blob
instead, so VULCAN should treat this table as register/sequence metadata and not
assume embedded MC code is directly available at that address.

## Decoded GFX/SMU facts

`GFX_Info` revision 2.1:

- GFX IP version: 8.1
- shader engines: 4
- shader arrays per engine: 1
- compute units per shader array: 9
- derived maximum compute units: 36
- backends per engine: 2
- texture channel caches: 8

This matches the RX 580/Polaris10 class topology expected by Linux `gfx_v8_0`.

`SMU_Info` revision 2.1:

- SMU version byte: `0x4a`
- four SCLK FCW/VCO ranges:
  - up to 375 MHz, postdiv 4
  - up to 750 MHz, postdiv 3
  - up to 1500 MHz, postdiv 2
  - up to 3000 MHz, postdiv 1

`FirmwareInfo` revision 2.2:

- default engine clock: 300 MHz
- default memory clock: 300 MHz
- GPU PLL output frequency: 3600 MHz
- core reference clock: 100 MHz
- memory reference clock: 100 MHz
- boot VDDC: 900 mV
- boot VDDCI: 850 mV
- boot MVDDC/VDDGFX fields are zero in this ROM

## Decoded PowerPlay facts

`PowerPlayInfo` has common-table format/content revision 7.1.  This passes
Linux's Polaris/Tonga PPTable minimum check (`ATOM_Tonga_TABLE_REVISION_TONGA`
is 7).  The packed header structure is 77 bytes and the complete table is 812
bytes.

Platform capabilities `0x01028000` decode to:

- dynamic VDDCI control
- BACO support
- combined peak-current-control/thermal signal

Other header values:

- maximum overdrive engine clock: 2000 MHz
- maximum overdrive memory clock: 2100 MHz
- power control limit: 50
- ULV voltage offset: 50 mV

Power states:

- state 0: boot state, engine/memory clock index pair 0/0
- state 1: performance state, engine clock index pair 7/0, memory clock index pair 1/0

SCLK dependency table revision 1 uses Polaris 15-byte entries:

| DPM | clock | VDDC index | VDDC offset | CKS disable bit | SCLK offset |
|---:|---:|---:|---:|---|---:|
| 0 | 300 MHz | 0 | 0 mV | set | 0 |
| 1 | 466 MHz | 1 | -26 mV | set | 0 |
| 2 | 751 MHz | 2 | -26 mV | clear | 3000 |
| 3 | 1019 MHz | 3 | -26 mV | clear | 3000 |
| 4 | 1074 MHz | 4 | -26 mV | clear | 5000 |
| 5 | 1126 MHz | 5 | -26 mV | clear | 5000 |
| 6 | 1169 MHz | 6 | -26 mV | clear | 5000 |
| 7 | 1226 MHz | 7 | 0 mV | clear | 5000 |

MCLK dependency table:

| DPM | clock | VDDC index | VDDCI | MVDD |
|---:|---:|---:|---:|---:|
| 0 | 300 MHz | 0 | 850 mV | 1000 mV |
| 1 | 1750 MHz | 11 | 900 mV | 1000 mV |

VDDC lookup table has 15 entries.  Entries 1-7 are sentinel-like values
`0xff02..0xff08`; entries with plain millivolt values include 800, 850, 900,
950, 1000, 1050, 1100, and 1150 mV.  Preserve the raw values exactly; Linux
passes them through before later power logic interprets/indexes them.

PCIe table revision 1 uses Polaris10 8-byte entries and has three entries.  The
raw generation bytes are 0, 0, and 2 with lane-width byte 16; do not reinterpret
these as Linux PCIe generation numbers without following the SMU7 conversion
path.

Fan/thermal table revision 9:

- hysteresis: 3 C
- minimum/medium/high thresholds: 40/65/85 C
- maximum temperature: 109 C
- target temperature: 70 C
- minimum PWM limit: 35
- maximum fan RPM: 3000

## Comparison against Linux amdgpu expectations

1. `PowerPlayInfo` format revision 7 satisfies Linux's minimum PPTable format
   check.
2. `GFX_Info` reports GFX IP 8.x, matching the `gfx_v8_0` Polaris implementation.
3. The SCLK and PCIe PowerPlay subtables are revision 1, selecting the Polaris
   record formats in Linux (`ATOM_Polaris_SCLK_Dependency_Record` and
   `ATOM_Polaris10_PCIE_Record`).
4. `VRAM_Info` is revision 2.2.  Linux's legacy
   `amdgpu_atombios_init_mc_reg_table` only accepts revision 2.1 and would reject
   this table.  Therefore VULCAN must not copy that helper blindly.  Task 05
   needs to establish the actual Polaris memory-init path from `gmc_v8_0` and
   the atom interpreter call graph.
5. `SMC_Init` is absent.  Polaris SMU initialization must follow the external
   `polaris10_smc.bin` path rather than an ATOM `SMC_Init` call.
6. The command tables are bytecode programs.  This inventory establishes their
   presence, offsets, sizes, revisions, and hashes, but execution semantics must
   be derived from Linux's atom interpreter in task 05.

## Reproduction

```sh
python3 amd-bridge/scripts/parse-vbios-atom.py \
  amd-bridge/vbios.bin \
  --output evidence/vbios/atom-tables.json \
  --strict
```

A successful run prints the ROM checksum status, command/data table counts,
GFX topology, SCLK/MCLK ranges, and the Hynix GDDR5 module summary, and exits 0.
