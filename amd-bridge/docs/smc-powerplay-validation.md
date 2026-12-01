# VULCAN-09 SMC / PowerPlay validation

Date: 2026-11-27

## Result

Polaris10 SMC firmware was loaded and started without runtime ATOM execution. The SMC is running, the firmware interrupt-enabled flag is set, clock telemetry messages are answered, and the BAR0 VRAM aperture still passes after SMC activity.

## Bulk/register streaming

`streamregs` now streams a binary `VSW1` BAR5 write plan over one persistent user-client connection. Smoke test: 2048 writes in about 0.040 s (~50k writes/s), versus the prior process-per-write baseline.

Important SMC upload constraint: the current DEXT write primitive reads back every written register. Because a read of `SMC_IND_DATA_11` may interact with indirect auto-increment state, the SMC firmware upload must use per-address writes with auto-increment disabled. This remains fast: the Polaris SMC image uploaded in about 1.2 s with sparse readback verification.

## SMC start sequence validated

The card reported protected-mode SMU state and selected `polaris10_smc.bin` (`SMU_FIRMWARE` initially `0x30006`). The staged sequence was:

1. Assert `SMC_SYSCON_RESET_CNTL.rst_reg`.
2. Upload the common-firmware ucode payload (offset `0x100`, size `0x1fba8`) to SMC SRAM at `0x20000` using per-address indirect writes.
3. Clear indirect `SMU_STATUS`.
4. Enable the SMC clock and deassert reset.
5. Observe RCU interrupt/boot status.
6. Send the protected-mode test message with argument `0x20000` and observe `SMU_STATUS = 0x3` (`SMU_DONE|SMU_PASS`).
7. Clear `FIRMWARE_FLAGS`, toggle reset, and wait for firmware initialization.

Post-start evidence:

- `ixSMC_PC_C = 0x2055c`
- `FIRMWARE_FLAGS & INTERRUPTS_ENABLED != 0`
- `SMU_STATUS = 0x3`
- SMC running predicate true

Note: the first live proof used message `0x200` based on the working reference constant. Upstream Linux `smu7_ppsmc.h` defines `PPSMC_MSG_Test` as `0x100`; the script has been corrected to `0x100`. Message `0x200` is also the runtime `API_GetSclkFrequency` telemetry query, so future cold-start validation should re-check exact protected-mode behavior after a clean lifecycle.

## Telemetry proof

Read-only PowerPlay API messages returned response `1`:

- `API_GetSclkFrequency (0x200)` returned `0x34bc` = 13500 units of 10 kHz, approximately 135 MHz.
- `API_GetMclkFrequency (0x201)` returned `0x3a98` = 15000 units of 10 kHz, approximately 150 MHz.

`API_GetSclkBusy`, `API_GetMclkBusy`, and `API_GetAsicPower` returned `0xfe` (unsupported) on this firmware/boot configuration; they were not required for the pass gate.

## VRAM preservation proof

After SMC start and telemetry queries, BAR0 writes at `0x2000`, `0x100000`, and `0x8000000` survived HDP flush/invalidate and inverse-pattern validation. MC gates remained correct.

## Evidence

- `evidence/smc/smc-preprobe.json`
- `evidence/smc/smc-upload-stage-per-address.json`
- `evidence/smc/smc-test-stage.json`
- `evidence/smc/smc-phase2-proof.json`
- `evidence/smc/smc-telemetry-proof.json`
- `evidence/smc/post-smc-bar0-vram-proof.json`
- `evidence/smc/guard-smc-evidence.json`
- `evidence/gmc/streamregs-smoke.txt`

## Scripts

- `amd-bridge/scripts/probe-smc-start.py`
- `amd-bridge/scripts/query-smc-telemetry.py`
- `amd-bridge/scripts/verify-smc-evidence.py`

## Delegated research follow-up

Delegated source review confirmed the register indexes, firmware header layout, protected/unprotected branch decision, and upstream `PPSMC_MSG_Test = 0x100` correction. Its proposed `PPSMC_MSG_GetUcodeVersion (0x25b)` liveness query was tested on the running SMC and returned `0xff` rather than success, so it is not used as a pass gate. `PPSMC_MSG_IsDeviceRunning (0x262)` returned response `1` while the SMC running predicate remained true; see `evidence/smc/smc-liveness-proof.json`.
