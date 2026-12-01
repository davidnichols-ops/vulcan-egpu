# AMD Bridge — Historical Bring-Up Devlog (Phases 1–3)

> **Looking to install or use Vulcan?** Start with the top-level **[README.md](../README.md)** and **[docs/SETUP.md](../docs/SETUP.md)**.
> The notes below are the original chronological hardware bring-up log from early Phase 1–3 development (preserved for DriverKit / PCIe / reset-proof reference). All phases through full bare-metal LLM inference are now complete.

## Goal
Bridge an AMD RX 580 (Polaris 20, device 0x67DF) connected via Thunderbolt eGPU
to Apple Silicon (M4 MacBook Air) for compute offload. No AMD driver exists
on arm64 macOS — we're building one from scratch.

## Hardware
- **Host**: Apple M4 MacBook Air (Mac16,12), 16GB, macOS 26 (Tahoe)
- **eGPU**: AMD Radeon RX 580 (Polaris 20) in Thunderbolt enclosure
- **Link**: Thunderbolt 3, 40 Gb/s, tunneled via USB4
- **PCI address**: Bus 3, Device 0, Function 0 (3:0:0)

## PCIe Enumeration (confirmed via IOKit)
| Field | Value |
|---|---|
| Vendor / Device | 0x1002 / 0x67DF (AMD RX 580) |
| Subsystem | 0x1682:0x9470 (PowerColor/TUL) |
| Revision | 0xCF |
| Class | 0x030000 (Display controller) |
| Tunneled | Yes (IOPCITunnelled) |
| IOMMU | DART (IODARTMapper) |
| DriverKit entitlement | com.apple.developer.driverkit.transport.pci |

## BAR Layout (confirmed)
| BAR | Address | Size | Purpose |
|---|---|---|---|
| BAR0 | 0xA3B0000000 | 256 MB | framebuffer/display aperture, not register MMIO |
| BAR2 | 0xA50000000 | 2 MB | Doorbell MMIO (compute queues) |
| BAR4a | 0xA0000000 | 256 KB | I/O ports |
| BAR4b | 0xA0040000 | 128 KB | I/O ports |
| BAR5 | runtime-resolved, memory index 2 | 256 KB | Polaris register MMIO (GRBM/SRBM) |

## Capabilities
Resizable BAR, ATS, PRI, PASID, MSI, AER, L1 PM substates, VSEC

## Phase Status
1. **Phase 1 — BAR0 probe**: ✅ DONE. Device found, BARs confirmed, no user-space access without driver.
2. **Phase 2 — amdgpu study**: IN PROGRESS. Mapping Linux amdgpu init sequence.
3. **Phase 3 — Driver (DEXT or kext)**: IN PROGRESS. Researching kext path (Reduced Security) and DEXT path (SIP disable).
4. **Phase 4 — GPU wake**: PENDING. Replicate amdgpu power-up sequence.
5. **Phase 5 — Compute queue**: PENDING. Submit AQL packet to doorbell BAR2.
6. **Phase 6 — Bridge**: PENDING. Wrap for Apple Silicon compute offload.

## Phase 1 Results
- `IOServiceOpen` on bare IOPCIDevice returns `kIOReturnUnsupported` (no user client)
- Apple Silicon DART IOMMU prevents direct physical memory mapping
- DriverKit DEXT entitlement is present on the device (Apple allows it)
- No codesigning identity available on this machine
- SIP is enabled (blocks `systemextensionsctl developer on`)

## Next Steps
- Study amdgpu register init sequence (Phase 2)
- Choose kext (Reduced Security) vs DEXT (SIP disable) path (Phase 3)
- Build minimal driver that maps BAR5 and reads GRBM_STATUS
- Replicate GPU power-up sequence
- Submit first compute kernel via AQL

## Project Structure
- `Sources/amd-probe/main.swift` — Phase 1 user-space probe tool
- `Package.swift` — Swift Package Manager build

## Properly signed DriverKit path · 2026-11-25

This vendored copy now contains two parallel build paths:

1. `VulcanAMDBridge.xcodeproj` generated from `project.yml` by XcodeGen. This
   is the preferred path for real signing because Xcode 16+ can automatically
   create the development provisioning profiles needed by DriverKit.
2. `scripts/build-signed-app.sh`, a transparent manual packaging path. It
   builds the DEXT, embeds it in `dist/VulcanAMDBridge.app` under
   `Contents/Library/SystemExtensions`, and can embed manually downloaded
   provisioning profiles.

Validated locally:

- DriverKit 27.2 SDK compile succeeds.
- Xcode build succeeds with `CODE_SIGNING_ALLOWED=NO`.
- The Xcode product has the required host-app layout:
  `VulcanAMDBridge.app/Contents/Library/SystemExtensions/com.davidnicholsops.vulcan.amdrx580.dext`.
- The unsigned host binary responds to `help` and `status`.
- The ad-hoc signed app is killed at launch because restricted DriverKit
  entitlements require a real provisioning profile. That is expected and is
  not a host-code failure.

Corrections made while packaging:

- `com.apple.developer.driverkit.transport.pci` is now the development-only
  wildcard form documented by Apple DTS:
  `IOPCIPrimaryMatch = "0xFFFFFFFF&0x00000000"`.
  The exact-device form `IOPCIMatch = "0x67df1002"` remains in the driver's
  IOKit personality, so matching is still narrowed to the AMD GPU.
- Polaris status-register offsets are corrected to `GRBM_STATUS=0x8010`,
  `GRBM_STATUS2=0x8008`, and `SRBM_STATUS=0x0E50`.
- BAR reads resolve the memory index with `GetBARInfo` instead of assuming
  BAR0/BAR2 are memory indexes 0/1. Polaris register reads now use BAR5, the
  256 KiB register MMIO aperture used by Linux `amdgpu` for `1002:67df`;
  BAR0 is the 256 MiB framebuffer aperture and BAR2 is the 2 MiB doorbell
  aperture.
- The user client is created through `IOService::Create` and a
  `UserClientProperties` personality dictionary, matching production DEXTs.
- The host uses scoped `com.apple.developer.driverkit.userclient-access`
  rather than the broad `allow-any-userclient-access` driver entitlement.

## Signed development setup required next

A free Apple ID or Xcode personal team is not enough; System Extension
capability requires a paid Apple Developer Program team. As of this inventory,
Xcode has no Apple IDs configured and `security find-identity -v -p codesigning`
reports zero valid identities.

Steps:

1. Sign in to Xcode → Settings → Accounts with the paid Apple Developer
   account.
2. Register your Mac in the Apple Developer portal if Xcode does not do it automatically.
3. Open `VulcanAMDBridge.xcodeproj` in Xcode.
4. Build with the helper, substituting the paid team ID:

   ```sh
   ./scripts/build-xcode-signed.sh ABCDEFGHIJ
   ```

   The helper regenerates the project, passes `DEVELOPMENT_TEAM`, enables
   automatic signing, and permits xcodebuild to create/update profiles and
   register this Mac. Alternatively open `VulcanAMDBridge.xcodeproj`, select
   the team for both targets, and build the `VulcanAMDBridge` scheme manually.
5. Keep automatic signing enabled. The DEXT entitlement file already uses the
   development-only PCI wildcard; no special Apple entitlement approval should
   be required for local development on a paid account.
6. Confirm the built app contains
   `Contents/Library/SystemExtensions/com.davidnicholsops.vulcan.amdrx580.dext` and both bundles embed
   provisioning profiles.
7. Copy the built app to `/Applications/VulcanAMDBridge.app`. Activation from
   the build directory is rejected unless system-extension developer mode is
   enabled; `/Applications` is the normal SIP-compatible location.
8. Run:

   ```sh
   /Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge activate
   systemextensionsctl list
   /Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge status
   /Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge probe
   ```

9. Approve the system extension in System Settings if macOS asks.

The manual script remains useful for inspecting exactly what is signed:

```sh
cd amd-bridge
DEXT_SIGN_IDENTITY='Apple Development: NAME (TEAMID)' \
APP_SIGN_IDENTITY='Apple Development: NAME (TEAMID)' \
DEXT_PROFILE=/path/to/amdrx580.provisionprofile \
APP_PROFILE=/path/to/amdbhost.provisionprofile \
  ./scripts/build-signed-app.sh
```

Xcode 27.2 currently emits CoreDevice/CoreSimulator mismatch warnings on this
machine, but the macOS/DriverKit targets still compile. Those simulator
warnings are not the driver blocker.

## SIP-off local-development path · selected 2026-11-25

David selected the local experimental path because this machine has no paid
Apple Developer Program account. Apple's DriverKit documentation and WWDC20
session 10210 describe this exact development mode: disable SIP, sign the DEXT
to run locally, include the required entitlements, and activate it through a
system-extension host app. No provisioning profile or Apple entitlement
approval is needed for this local mode. This is not a distribution path.

Current preparation status:

- `scripts/build-signed-app.sh` builds a fresh ad-hoc signed package at
  `dist/VulcanAMDBridge.app` with exit code 0.
- The embedded DEXT is at
  `dist/VulcanAMDBridge.app/Contents/Library/SystemExtensions/com.davidnicholsops.vulcan.amdrx580.dext`.
- Both host and DEXT are ad-hoc signed with the required entitlements embedded.
- The Xcode project also builds with signing disabled for compile validation.
- `scripts/preflight-local-dev.sh` passes GPU enumeration, package structure,
  signatures, entitlements, and the AMFI boot argument. Its only blocking
  failure is that SIP is still enabled.
- `boot-args` already contains `amfi_get_out_of_my_way=1`.

Important correction made before first activation: Polaris register reads now
use BAR5. Linux `amdgpu` evidence for the same `1002:67df` device shows a
262144-byte register MMIO aperture. The old BAR0 reads would have sampled the
framebuffer aperture, not the register file.

### One-time security change requiring physical access

Disabling SIP materially weakens macOS security. Keep this state only for the
experiment, preferably with sensitive data disconnected or backed up.

1. Shut down the Mac completely.
2. Press and hold the power button until **Loading startup options** appears.
3. Choose **Options → Continue** and authenticate as an administrator.
4. Open **Utilities → Terminal**.
5. Run:

   ```sh
   csrutil disable
   ```

6. Restart normally.

### Activation after the SIP-off reboot

Run:

```sh
cd amd-bridge
./scripts/activate-local-dev.sh
```

The script rebuilds the package, reruns preflight, enables
`systemextensionsctl developer on`, submits the activation request, captures
evidence under `evidence/local-dev/`, checks registry status, and probes PCI
configuration plus Polaris registers. If macOS asks for approval, open
**System Settings → Privacy & Security**, allow the VulcanAMDBridge system
extension, and rerun the same script.

Independent verification:

```sh
./scripts/verify-local-dev.sh
systemextensionsctl list | grep -i vulcan
```

A successful first probe should show PCI vendor/device `0x67df1002` in the low
32-bit identity word layout, BAR5 size `262144`, and non-`0xffffffff` values
for at least some Polaris status registers.

### First successful activation and probe · 2026-11-25 16:25

The SIP-off DriverKit path is now proven end-to-end on this machine:

- `systemextensionsctl list` reports
  `com.davidnicholsops.vulcan.amdrx580 [activated enabled]`.
- The host finds the `IOUserService` with `IOUserClass = "AMDRX580Driver"`.
- The DriverKit process is running as user `_driverkit` from
  `/Library/SystemExtensions/.../com.davidnicholsops.vulcan.amdrx580.dext`.
- The host successfully opened the scoped user client.

First real probe output:

```text
PCI vendor/device     = 0x67df1002
PCI class/revision    = 0x030000cf
PCI command/status    = 0x00100002
BAR0 memoryIndex=0 size=268435456
BAR2 memoryIndex=1 size=2097152
BAR5 memoryIndex=2 size=262144 (register MMIO)
GRBM_STATUS    [0x8010] = 0x00003028
GRBM_STATUS2   [0x8008] = 0x00000008
SRBM_STATUS    [0x0e50] = 0x20000040
SRBM_GFX_CNTL  [0x0e44] = 0x00000000
```

Non-obvious activation blockers fixed to reach this state:

1. Apple bug FB15590713: the `.dext` bundle filename and executable name must
   equal `CFBundleIdentifier`; `AMDRX580.dext` was invisible to `sysextd`.
2. The DEXT needs `OSBundleUsageDescription` in its `Info.plist` before
   sysextd will accept the activation request.
3. The DEXT must be signed with `--options library,runtime` in this ad-hoc
   SIP-off mode so AMFI does not strip DriverKit entitlements.
4. DriverKit executables on Apple Silicon must be `arm64e`. An `arm64` binary
   is rejected by the kernel with `Exec format error` and the log message
   `disallowing arm64 platform driverkit binary ... should be arm64e`.
5. The stale `/Library/Extensions/AMDRX580.kext` was loaded once SIP was
   disabled and occupied the same `IOPCIDevice`, preventing the DEXT from
   binding. It was first unloaded with
   `sudo kmutil unload -b com.amd-bridge.kext.AMDRX580`, then persistently
   disabled by renaming it to `/Library/Extensions/AMDRX580.kext.disabled`.
   At that time no AMD kext remained loaded and the DEXT probe still exited 0. After later reboots, `kmutil showloaded` has again listed the stale kext even though its bundle is renamed; it does not currently prevent the DEXT from binding, but this remains a lifecycle caveat to investigate.

Evidence captured through MAOS guards:

- `../evidence/local-dev/build-arm64e-evidence.json`
- `../evidence/local-dev/probe-attached-evidence.json`
- `../evidence/local-dev/verify-attached-evidence.json`


### Controlled write/channel proof · 2026-11-25 17:16

Task VULCAN-01 is now empirically proven. The DEXT exposes explicit,
bounds-checked control operations; it still performs no implicit hardware
initialization writes in `Start()`.

Host commands added:

```text
readreg OFFSET                   read one aligned BAR5 register
writereg OFFSET VALUE            write one aligned BAR5 register; print old/readback
rmwreg OFFSET MASK BITS          masked read-modify-write; print old/written/readback
writeconfig16 OFFSET VALUE       write one 16-bit PCI config register
snapshot [PATH]                  capture control-register evidence as JSON
```

Validated mutations, each followed by restore:

- BAR5 direct write at byte offset `0x1724`
  (`mmBIOS_SCRATCH_0`, Polaris dword register index `0x05c9`):
  `0x00000000 -> 0x564c434e`, independently reread, then restored to zero.
- BAR5 masked write at the same offset: mask `0x0000ffff`, bits `0x00004242`,
  producing `0x564c4242`, independently reread, then restored.
- PCI command register bus-master bit: `0x0002 -> 0x0006 -> 0x0002`.
  The combined command/status probe changed from `0x00100002` to
  `0x00100006` and back.

The repeatable proof is `./scripts/prove-control-channel.sh`. It captures a
post-restore snapshot at `../evidence/control/control-proof-post-restore.json`.
MAOS guard evidence:

- `../evidence/control/guard-control-channel-proof.json`
- `../evidence/control/guard-build-write-support.json`

DriverKit replacement lifecycle lessons:

1. Replacing a same-version DEXT can install the new bundle while the old
   `_driverkit` process continues to own the service.
2. `CFBundleVersion` for a DEXT must be a valid kext-style version. Plain
   epoch integers and `YYYYMMDDHHMMSS` values are rejected by kernelmanagerd
   with `must be a valid kext version`.
3. Valid dotted versions such as `1.0.2` activate correctly. The build now
   uses a persistent counter to emit monotonic kext-style versions.
4. If the old process cannot terminate, reboot is the reliable cleanup path;
   after reboot, the newest valid enabled version should launch cleanly.

Current post-reboot state: version `1.0/1.0.2` is `[activated enabled]`, the
process runs from the new `/Library/SystemExtensions/AE3DCCC5-...` bundle, and
the control proof exits 0.


### PCIe power/link and bus-master baseline · 2026-11-25 17:20

VULCAN-02 is complete. New host commands `readconfig32` and `configcaps` walk
and decode PCI capabilities without requiring a DEXT replacement.

Measured baseline:

```text
command=0x0002 memory=1 io=0 busmaster=0       # before decision
power-state=D0
PCIe device type=endpoint
link=max x16 / Gen3 8GT/s, negotiated x4 / 8GT/s
link-control=0x0000
MSI present, 64-bit capable, currently disabled
```

`IOPCIDevice::Open` did not leave the standard PCI bus-master bit set, despite
the documentation comment suggesting that open manages it. Since DMA is
impossible without bus-mastering and no DMA mappings exist yet, the bit was
explicitly enabled and left enabled:

```text
PCI command 0x0002 -> 0x0006
```

After enabling, power remained D0 and the negotiated link remained x4/8GT/s.
The repeatable baseline enforcement script is
`./scripts/establish-pcie-baseline.sh`; it fails if memory decoding, D0, Gen3
link speed, x4 width, or bus-mastering is absent. Evidence:

- `../evidence/control/pcie-baseline-busmaster-enabled.json`
- `../evidence/control/guard-pcie-baseline.json`

Note: this baseline is currently host-enforced after boot. When the DEXT next
needs a code change for DMA work, it should also assert memory decoding and
bus-mastering during `Start()` so the baseline does not depend on remembering
to run the host script.


### Polaris firmware inventory · 2026-11-25 17:22

VULCAN-03 is complete. Firmware selection was derived from Linux `amdgpu`
v6.6 rather than guessed. This card is PCI device `0x67df`, revision `0xcf`;
it is not a Polaris10 P20/P30 kicker variant, so normal `polaris10_mc.bin` and
`polaris10_smc.bin`/`polaris10_smc_sk.bin` paths apply.

Inventory location:

- `firmware/manifest.json`
- `firmware/amdgpu/`
- `firmware/LICENSE.amdgpu`

The manifest pins upstream linux-firmware commit
`16a7a3f83c2f83239b0395faac8da4acbbbb0ffe` and records size plus SHA-256 for
16 blobs: MC, both SMU variants, preferred/fallback CP CE/PFP/ME/MEC/MEC2,
RLC, and both SDMA engines. SDMA is inventoried for completeness but is not
needed for the first CP NOP/memory-write proof.

License posture: AMD permits binary-only redistribution with the license
notice reproduced; the license prohibits reverse engineering, decompilation,
or disassembly of the firmware itself. VULCAN therefore treats these blobs as
opaque data and uses Linux driver source/register behavior—not firmware
disassembly—as the initialization reference.

Verification: `./scripts/verify-firmware-inventory.sh`; guard evidence is
`../evidence/firmware/guard-firmware-inventory.json`.

### Cleanup after the experiment

Deactivate the extension:

```sh
dist/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge deactivate
```

Then return to recoveryOS, run `csrutil enable`, and restart. Consider removing
the AMFI boot argument after the experiment if it is no longer needed.

### Controlled reset and settle validation · 2026-11-26

VULCAN-07 is complete. The vendor PCI-config reset write at config dword `0x7c`
was empirically rejected as a proof mechanism: config-write mechanics completed,
but internal CP/GRBM state did not reset. The accepted mechanism is the Linux
`gfx_v8_0` selective GRBM/SRBM soft-reset sequence implemented in
`./scripts/prove-grbm-soft-reset.py`.

Live result:

```text
GRBM_STATUS  0xa0003028 -> 0x00003028
GRBM_STATUS2 0x52000008 -> 0x00000008
GUI_ACTIVE/CP_BUSY/CPF_BUSY/CPG_BUSY -> clear
GRBM_SOFT_RESET and SRBM_SOFT_RESET -> deasserted
```

The proof computed Linux-style masks `GRBM_SOFT_RESET=0x000f0001` and
`SRBM_SOFT_RESET=0x00000100`, stalled/cleared GFX through `GMCON_DEBUG`,
asserted/deasserted only the required blocks, and left CP parsers halted because
no validated ring exists yet.

Evidence:

- `../evidence/reset/grbm-soft-reset-evidence.json`
- `../evidence/reset/grbm-soft-reset-run.txt`
- `../evidence/reset/guard-grbm-soft-reset-evidence.json`
- detailed writeup: `docs/controlled-reset-validation.md`

Important safety lesson: CP ring registers are not harmless canaries. Do not
write `CP_RB0_WPTR` or ring-control registers again until a real DMA-backed
ring exists in VULCAN-11.
