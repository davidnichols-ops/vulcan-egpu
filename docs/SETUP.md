# Vulcan Setup Guide — Apple Silicon + AMD Polaris eGPU

This guide walks through setting up **Vulcan** from a clean clone on an Apple Silicon Mac (`M1` / `M2` / `M3` / `M4`) connected to an **AMD Radeon RX 470 / RX 570 / RX 580** (`Polaris 10 / Ellesmere`, PCI `1002:67df`) over Thunderbolt 3/4.

> **Important:** Apple Silicon macOS does not ship kernel drivers (`kexts`) for external AMD GPUs. Vulcan uses an official Apple **DriverKit (`PCIDriverKit`)** system extension that runs entirely in userspace to expose PCIe BAR0/BAR5 + Apple DART DMA buffers to `libvulcan`.

---

## 1. Hardware & Software Requirements

- **Mac:** Any Apple Silicon Mac (`arm64`, macOS 14+ recommended) with Thunderbolt 3/4
- **eGPU:** Thunderbolt 3/4 PCIe enclosure (e.g., Razer Core X, Mantiz, ADT-Link UT3G, Sonnet Breakaway Box) with sufficient PSU power
- **GPU:** AMD Radeon **RX 470 / RX 570 / RX 580** (Polaris 10, PCI Vendor `0x1002`, Device `0x67df`, 4 GB or 8 GB GDDR5; 8 GB recommended for 7B/8B LLMs)
- **Tools:** Xcode + Xcode Command Line Tools (`clang`, `codesign`, `swiftc`), Python 3.9+

Verify macOS sees the card on the Thunderbolt bus before installing the driver:

```bash
ioreg -r -c IOPCIDevice -l | grep -B 4 -A 8 '67df'
```

You should see an `IOPCIDevice` with `vendor-id = <02100000>` and `device-id = <df670000>`.

---

## 2. Installing & Activating the `PCIDriverKit` Bridge (`VulcanAMDBridge.app`)

DriverKit PCIe system extensions require **either** (A) local development mode (free, no paid Apple Developer account required) **or** (B) an Apple Developer Program account with the `com.apple.developer.driverkit.transport.pci` entitlement.

### Option A: Local Development Mode (No Paid Apple Developer Account)

This follows Apple's official DriverKit local development workflow (WWDC20 Session 10210):

1. **Disable SIP once in macOS Recovery** (requires physical power button):
   - Shut down the Mac completely, then hold the power button until **Loading startup options** appears.
   - Select **Options → Continue** → open **Utilities → Terminal** and run:
     ```bash
     csrutil disable
     ```
   - Reboot back into macOS.

2. **Enable DriverKit developer mode:**
   ```bash
   systemextensionsctl developer on
   ```

3. **Build, ad-hoc sign, and activate `VulcanAMDBridge.app`:**
   ```bash
   cd amd-bridge
   ./scripts/activate-local-dev.sh
   ```
   If macOS displays a System Extension Blocked prompt, open **System Settings → Privacy & Security**, allow **VulcanAMDBridge**, and re-run `./scripts/activate-local-dev.sh`.

4. **Verify activation:**
   ```bash
   ./scripts/verify-local-dev.sh
   systemextensionsctl list
   ```
   You should see `com.davidnicholsops.vulcan.amdrx580 [activated enabled]` and `/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge probe` returning your card's PCI ID (`1002:67df`).

### Option B: Signed Build with Your Own Apple Developer Team

If you have a paid Apple Developer Program account with `PCIDriverKit` entitlements, pass your own bundle IDs and signing identities:

```bash
cd amd-bridge
DEXT_BUNDLE_ID="com.yourorg.vulcan.amdrx580" \
APP_BUNDLE_ID="com.yourorg.vulcan.amdbhost" \
DEXT_SIGN_IDENTITY="Apple Development: YOUR NAME (TEAMID)" \
APP_SIGN_IDENTITY="Apple Development: YOUR NAME (TEAMID)" \
DEXT_PROFILE=/path/to/dext.provisionprofile \
APP_PROFILE=/path/to/host.provisionprofile \
  ./scripts/build-signed-app.sh
```

Then export `VULCAN_DEXT_BUNDLE_ID` in your shell so `libvulcan` and all C tools connect to your bundle ID:

```bash
export VULCAN_DEXT_BUNDLE_ID="com.yourorg.vulcan.amdrx580"
```

---

## 3. Fetch Official AMD Polaris 10 Firmware

Vulcan does **not** redistribute proprietary AMD microcode in git. Fetch and SHA-256 verify all 16 Polaris 10 blobs + `LICENSE.amdgpu` directly from upstream `linux-firmware` using the pinned manifest ([amd-bridge/firmware/manifest.json](../amd-bridge/firmware/manifest.json)):

```bash
make firmware
```

To verify existing local firmware blobs offline at any time:

```bash
make firmware-check
```

---

## 4. Build Tools, Unlock the GPU & Verify Hardware

Run the one-command bring-up and verification sequence from the repository root:

```bash
# 1. Compile and codesign all C tools and libvulcan examples
make all

# 2. Dump your card's authentic SPI VBIOS, train GDDR5, boot SMC + 9 IP ucodes,
#    and unlock factory clocks (1126 MHz SCLK / 1750 MHz MCLK)
make unlock

# 3. Run the libvulcan SAXPY compute test (1M floats) + 256 MiB GDDR5 bandwidth check
make verify
```

Expected healthy output:
- `examples/hello-gcn3`: `Accuracy: max_err=0.0000000 mismatches=0 -> PASS`, `VM_FAULT=0x00000000`
- `vulcan-bw`: `GDDR5_STREAM_256MiB: ~168 GB/s`, `grbm=0x00003028 fault=0x00000000`

> **Tip (Lower Power / Cooler Clocks):** Pass `--safe` for conservative `1019/1500 MHz` clocks:
> `./scripts/vulcan-unlock.sh --safe`

---

## 5. Run Local LLMs & OpenAI-Compatible API

Download any supported GGUF model into `amd-bridge/models/` and launch **Vulcan Studio**:

```bash
# Example 1: Llama-3.1-8B-Instruct Q4_K_M (~4.9 GB, 100 tok/s prefill, 22 tok/s decode, 8K FP16 KV)
python3 amd-bridge/tools/vulcan-chat.py --engine llama31 --model /path/to/your-llama31-8b.Q4_K_M.gguf --open

# Example 2: Mistral-7B-Instruct-v0.2 Q4_K_M (~4.4 GB, 100 tok/s prefill, 23 tok/s decode, 8K FP16 KV)
python3 amd-bridge/tools/vulcan-chat.py --engine mistral7b --model /path/to/your-mistral-7b.Q4_K_M.gguf --open

# Example 3: Qwen3-4B Q4_0 (~2.4 GB, ~33.3 tok/s decode)
python3 amd-bridge/tools/vulcan-chat.py --engine qwen3 --model amd-bridge/models/Qwen3-4B-Q4_0.gguf --open
```

Any OpenAI-compatible client (Open WebUI, Cursor, `openai` Python SDK, `curl`) can talk to `http://127.0.0.1:8765/v1`:

```bash
curl http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"vulcan","messages":[{"role":"user","content":"Explain GCN3 wavefronts in 2 sentences."}],"max_tokens":128}'
```

---

## 6. Sleep/Wake & Troubleshooting

- **Mac woke up from sleep and GPU stopped responding?**
  macOS clears PCI MSE/BME during sleep. Simply re-run:
  ```bash
  ./scripts/vulcan-unlock.sh
  ```
  `vulcan-unlock.sh` automatically re-enables PCI memory/bus-master decoding, clears stuck `CP_STAT` via `GRBM_SOFT_RESET`, and restores clocks — **no reboot or eGPU power cycle needed**.

- **GPU hung while developing a custom GCN3 shader?**
  Run `./scripts/vulcan-unlock.sh --reset --safe`. Software `resetproof` recovers GRBM/CP/MC in ~8 seconds.

- **MC training fails or reports wrong VRAM size?**
  Delete `amd-bridge/vbios-live.bin` (if copied from another card), power-cycle the eGPU once, and re-run `./scripts/vulcan-unlock.sh` so `dump-rom` reads your physical card's exact SPI ROM (memory vendor timings vary between Samsung, Hynix, Elpida, and Micron GDDR5).

- **Cannot find DriverKit service (`IOServiceOpen failed`)?**
  Ensure `systemextensionsctl list` shows `[activated enabled]` and that your binary was signed with `amd-bridge/host/VulcanAMDBridge.entitlements.plist` (which grants `com.apple.developer.driverkit.userclient-access`). Running `make tools` signs all binaries automatically.
