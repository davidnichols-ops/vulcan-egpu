# Vulcan Setup Guide — Apple Silicon + AMD Polaris eGPU

This guide walks through setting up **Vulcan** from a clean clone on an Apple Silicon Mac (`M1` / `M2` / `M3` / `M4`) connected to an **AMD Radeon RX 470 / RX 480 / RX 570 / RX 580** (`Polaris 10`, PCI `1002:67df`) over Thunderbolt 3/4 — plus how to handle the macOS App Store security warning and how to cleanly undo everything if you ever want to go back.

> **Read this before touching Recovery Mode:**
> - **Compute-only:** HDMI and DisplayPort outputs on the eGPU stay black. macOS WindowServer does not use this driver; Vulcan is a headless compute and LLM accelerator.
> - **No paid Apple Developer account? Expect Permissive Security:** Option A below disables SIP (`csrutil disable`) and sets `amfi_get_out_of_my_way=1`. On Apple Silicon, that switches your macOS volume to **Permissive Security**, which **breaks FairPlay-encrypted Mac App Store & iOS apps** (regular internet `.dmg` / Homebrew Cask apps keep working fine). **Do not do this on a work or MDM-managed Mac.** See [Section 2.5](#25-handling-the-mac-app-store--permissive-security-warning) for real workarounds (including dual-booting a second APFS volume so your daily macOS stays on 100% Full Security).

---

## 1. Hardware & Software Requirements

- **Mac:** Any Apple Silicon Mac (`arm64`, macOS 14+ recommended) with Thunderbolt 3/4.
- **GPU:** AMD Radeon **RX 470 / RX 480 / RX 570 / RX 580** (Polaris 10, PCI Vendor `0x1002`, Device `0x67df`, 4 GB or 8 GB GDDR5).
  - **8 GB VRAM** is required for 7B/8B `Q4_K_M` LLMs (Llama-3.1-8B, Mistral-7B).
  - **4 GB VRAM** runs `Qwen3-4B Q4_0` (2.34 GiB), `stories15M`, and custom `libvulcan` compute kernels.
  - Other AMD GPUs (RX 560, Vega, RX 5700/6000/7000) have different PCI IDs/ISAs and will **not** match yet.
- **eGPU Enclosure & Power:** A Thunderbolt 3/4 PCIe enclosure (e.g., Razer Core X, Mantiz, Sonnet Breakaway Box) with 6-pin/8-pin PCIe power cables connected to the card (Polaris 10 draws 120–185W). *(Note: bare boards like the **ADT-Link UT3G** do not include a power supply or case — you must provide a separate ATX PSU.)*
- **Cable:** A genuine **Thunderbolt 3/4 or USB4 (40 Gbps)** cable (look for the lightning-bolt icon), plugged directly into a Thunderbolt port on the Mac. Standard USB-C charging cables do **not** carry PCIe and your GPU will not appear at all.
- **Full `Xcode.app` (not just Command Line Tools):** Apple only ships `DriverKit.sdk` and `iig` inside the full **Xcode.app** (~10+ GB). Check your active developer directory:
  ```bash
  xcode-select -p
  ```
  If it prints `/Library/Developer/CommandLineTools`, install Xcode (from the App Store *before* disabling SIP, or from [developer.apple.com](https://developer.apple.com/download/all/) / [`xcodes`](https://github.com/XcodesOrg/xcodes)) and select it:
  ```bash
  sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
  ```
- **Python 3.9+** (standard macOS/Homebrew Python works; zero pip packages required for Vulcan itself).

### Verify macOS Sees Your Card Over Thunderbolt

Plug in the powered eGPU and run:

```bash
ioreg -r -c IOPCIDevice -l | grep -B 4 -A 8 '67df'
```

You should see an `IOPCIDevice` with:
- `"vendor-id" = <02100000>` (little-endian `0x1002` = AMD)
- `"device-id" = <df670000>` (little-endian `0x67df` = Polaris 10: RX 470/480/570/580)

If nothing prints: check your Thunderbolt cable (must be TB3/TB4/USB4, not a USB-C charge cable), check the enclosure PSU + PCIe power plugs, and check **System Information → Thunderbolt/USB4** to confirm the enclosure is enumerating.

---

## 2. Installing & Activating the `PCIDriverKit` Bridge (`VulcanAMDBridge.app`)

Apple Silicon macOS ships no AMD kexts. Vulcan uses a userspace **DriverKit (`PCIDriverKit`)** system extension that gives userspace C code safe access to the card's PCIe registers (BAR0/BAR5) and a zero-copy Apple DART IOMMU DMA buffer.

You have two paths:
- **Option A (Free, local dev mode):** Works with no paid Apple Developer account, but requires disabling SIP + setting `amfi_get_out_of_my_way=1` (drops this macOS volume to Permissive Security).
- **Option B (Paid Apple Developer team with PCI DriverKit entitlement):** Keeps **100% Full Security with SIP ON**.

### Option A: Local Development Mode (Free — One Recovery Reboot)

What each flag actually does in plain English:
| Setting | Why Vulcan Needs It (Free Mode) | Security Tradeoff |
|---|---|---|
| `csrutil disable` | Allows `systemextensionsctl developer on` and ad-hoc DriverKit extensions | Drops this volume to **Permissive Security**; blocks FairPlay Mac App Store / iOS apps |
| `nvram boot-args="amfi_get_out_of_my_way=1"` | Lets ad-hoc signed binaries hold the restricted `driverkit.transport.pci` & `userclient-access` entitlements without an Apple provisioning profile | Relaxes macOS code-signing entitlement enforcement (AMFI) |
| `systemextensionsctl developer on` | Allows activating unsigned/ad-hoc system extensions locally | Scoped to System Extensions only |

**Steps (run everything from the repository root):**

1. **Boot into macOS Recovery once and set both flags together** (doing both in one trip avoids rebooting twice):
   - Shut down your Mac completely.
   - Press and **hold the power button** until **Loading startup options** appears.
   - Click **Options → Continue** and log in as an administrator.
   - From the top menu bar, open **Utilities → Terminal** and run:
     ```bash
     csrutil disable
     nvram boot-args="amfi_get_out_of_my_way=1"
     ```
     *(If you already have custom `boot-args`, run `nvram boot-args` first and append `amfi_get_out_of_my_way=1` instead of overwriting them.)*
   - Reboot back into macOS normally.

2. **Build, install to `/Applications/VulcanAMDBridge.app`, and activate the DriverKit extension:**
   Run from the repository root (don't `cd` away):
   ```bash
   ./amd-bridge/scripts/activate-local-dev.sh
   ```
   This script automatically builds the DEXT, runs the preflight checks, copies `VulcanAMDBridge.app` to `/Applications/VulcanAMDBridge.app`, turns on `systemextensionsctl developer on` (it will prompt for `sudo`), and requests activation.

   If macOS shows a **System Extension Blocked** popup:
   - Open **System Settings → Privacy & Security**, scroll down, and click **Allow** next to **VulcanAMDBridge**.
   - Re-run `./amd-bridge/scripts/activate-local-dev.sh`.

3. **Verify the DriverKit bridge is live:**
   ```bash
   ./amd-bridge/scripts/verify-local-dev.sh
   ```
   You should see `[activated enabled]` in `systemextensionsctl list` and `probe` reporting PCI device `1002:67df` with BAR0/BAR5 mapped.

### 2.5 Handling the Mac App Store / "Permissive Security" Warning

After disabling SIP on Apple Silicon, opening apps downloaded from the **Mac App Store** (and iOS/iPadOS apps on Mac) can trigger:

> *"To open this app, you'll need to start up your Mac from macOS Recovery and change the Security Policy to Full Security or Reduced Security."*

**Why it happens:** Apple's FairPlay DRM checks the Secure Enclave's `LocalPolicy` before decrypting App Store binaries and intentionally refuses to launch under Permissive Security. There is no Terminal command to bypass FairPlay while in Permissive Security. Regular internet `.dmg` / `.pkg` / Homebrew Cask apps do **not** use FairPlay DRM and keep working normally.

**Real workarounds:**

1. **Dual-boot a second macOS APFS volume (recommended if you rely on App Store / iOS apps):**
   Apple Silicon's Security Policy is **per-macOS-volume**, not machine-wide.
   - Open **Disk Utility**, select your APFS Container (`Container disk3`), click **`+` (Add APFS Volume)**, and name it e.g. `Macintosh HD - Vulcan`. (APFS volumes share free space dynamically — you don't have to carve out a rigid partition size; a bare macOS install uses ~30–40 GB.)
   - Download the macOS installer (`softwareupdate --fetch-full-installer`) and install macOS onto the new volume.
   - Boot into Recovery, select **only** the Vulcan volume when running `csrutil disable` (or select it in Startup Disk first), and install Vulcan there.
   - Your main macOS volume stays at **100% Full Security** with every App Store app, iOS app, and Apple Pay untouched. Hold the power button on startup whenever you want to switch volumes.
2. **Swap App Store apps for direct `.dmg` or Homebrew Cask versions:**
   If you only hit the popup on a few apps (Slack, Discord, Tailscale, VS Code, Bitwarden, Obsidian, Xcode, etc.), delete the App Store copy and install the direct `.dmg` or `brew install --cask <app>` version instead — those don't use App Store FairPlay DRM and work with SIP off.
3. **Use Option B (paid Apple Developer signing):** Keeps SIP ON and Full Security enabled.

### Option B: Signed Build with Your Own Apple Developer Team

If you have a paid Apple Developer Program account with `PCIDriverKit` entitlements, you can run Vulcan with **SIP ON and Full Security**:

```bash
cd amd-bridge
DEXT_BUNDLE_ID="com.yourorg.vulcan.amdrx580" \
APP_BUNDLE_ID="com.yourorg.vulcan.amdbhost" \
DEXT_SIGN_IDENTITY="Apple Development: YOUR NAME (TEAMID)" \
APP_SIGN_IDENTITY="Apple Development: YOUR NAME (TEAMID)" \
DEXT_PROFILE=/path/to/dext.provisionprofile \
APP_PROFILE=/path/to/host.provisionprofile \
  ./scripts/build-signed-app.sh

sudo rm -rf /Applications/VulcanAMDBridge.app
sudo cp -R dist/VulcanAMDBridge.app /Applications/VulcanAMDBridge.app
/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge activate
cd ..
```

Because SIP is enabled under Option B, macOS requires any C tool opening the DriverKit user client to also be signed with your real signing identity and matching bundle ID:

```bash
export VULCAN_DEXT_BUNDLE_ID="com.yourorg.vulcan.amdrx580"
# Update the bundle ID in amd-bridge/host/VulcanAMDBridge.entitlements.plist to match, then:
make all SIGN_IDENTITY="Apple Development: YOUR NAME (TEAMID)"
```

---

## 3. Fetch Official AMD Polaris 10 Firmware

Vulcan does **not** redistribute proprietary AMD microcode in git. From the **repository root**, fetch and SHA-256 verify all 16 official Polaris 10 blobs + `LICENSE.amdgpu` directly from upstream `linux-firmware` using the pinned manifest ([amd-bridge/firmware/manifest.json](../amd-bridge/firmware/manifest.json)):

```bash
make firmware
```

To verify existing local firmware blobs offline at any time:

```bash
make firmware-check
```

---

## 4. Build Tools, Unlock the GPU & Verify Hardware

From the **repository root**:

```bash
# 1. Compile and codesign all C tools and libvulcan examples
#    (macOS requires each binary to be signed with the DriverKit userclient entitlement)
make all

# 2. Wake up the cold GPU over Thunderbolt: dumps your card's exact SPI VBIOS,
#    loads AMD's official microcode, trains GDDR5, initializes the compute ring,
#    and boosts clocks from 300 MHz idle to 1126 MHz SCLK / 1750 MHz MCLK
make unlock

# 3. Run the standalone libvulcan SAXPY compute test (1M floats) + 256 MiB GDDR5 bandwidth check
make verify
```

> **Have a 4 GB card or seeing instability?** Default clocks (`1126/1750 MHz`) match an 8 GB RX 470. Some 4 GB RX 470s ship at 1650 MHz stock memory clock; try conservative `1019/1500 MHz` clocks first:
> ```bash
> ./scripts/vulcan-unlock.sh --safe
> ```
> You can also pick exact clocks with `./scripts/vulcan-unlock.sh --sclk 1200 --mclk 1750`.

Expected healthy `make verify` output:
- `examples/hello-gcn3`: `Accuracy: max_err=0.0000019 mismatches=0 -> PASS`, `VM_FAULT=0x00000000`
- `vulcan-bw`: `GDDR5_STREAM_256MiB: ~160-171 GB/s`, `grbm=0x00003028 fault=0x00000000`

---

## 5. Download a Model & Run Vulcan Studio + OpenAI API

Models are **not** bundled in git. Before downloading, check the **supported quantization & VRAM matrix** — Vulcan's hand-assembled GCN3 kernels only implement specific GGUF tensor types:

| `--engine` | Architecture | Supported Quantizations | Min VRAM | Typical Speed (RX 470) |
|---|---|---|---|---|
| `llama31` | Llama-3.1-8B-Instruct | **`Q4_K_M`**, `Q4_0`, `Q6_K` *(no Q5_K/Q8_0/IQ4)* | **8 GB** (~5.3 GiB) | **100 tok/s** prefill · **22.1 tok/s** decode |
| `mistral7b` | Mistral-7B-Instruct-v0.2 | **`Q4_K_M`**, `Q4_0`, `Q6_K` *(no Q5_K/Q8_0/IQ4)* | **8 GB** (~4.7 GiB) | **100 tok/s** prefill · **23.3 tok/s** decode |
| `qwen3` | Qwen3-4B | **`Q4_0`**, `Q4_1` **ONLY — NOT `Q4_K_M`!** | **4 GB+** (~2.34 GiB) | **33.3 tok/s** decode |
| `stories15m` | Karpathy `llama2.c` 15M | `FP32` (`.bin` + `tokenizer.bin`) | **4 GB+** (58 MiB) | **1,445 tok/s** decode |

### Copy-Pasteable Download Examples

Install the Hugging Face CLI if you don't have it (`brew install huggingface-cli` or `pip install huggingface_hub`), or download directly with `curl -L`:

```bash
mkdir -p amd-bridge/models

# Option 1 (8 GB cards): Llama-3.1-8B Q4_K_M — the abliterated Heretic build tested in our benchmarks
hf download mradermacher/gpt-4o-distil-Llama-3.1-8B-Instruct-PaperWitch-heresy-GGUF \
  gpt-4o-distil-Llama-3.1-8B-Instruct-PaperWitch-heresy.Q4_K_M.gguf \
  --local-dir amd-bridge/models

# Or any standard Llama-3.1-8B-Instruct Q4_K_M GGUF (e.g., bartowski / lmstudio-community):
# hf download bartowski/Meta-Llama-3.1-8B-Instruct-GGUF \
#   Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf --local-dir amd-bridge/models

# Option 2 (4 GB & 8 GB cards): Qwen3-4B Q4_0 (MUST be Q4_0, not Q4_K_M!)
hf download bartowski/Qwen_Qwen3-4B-GGUF \
  Qwen_Qwen3-4B-Q4_0.gguf \
  --local-dir amd-bridge/models

# Option 3 (for `make bench` or ultra-fast 1,445 tok/s smoke test): stories15M + tokenizer
curl -L -o amd-bridge/models/stories15M.bin \
  https://huggingface.co/karpathy/tinyllms/resolve/main/stories15M.bin
curl -L -o amd-bridge/models/tokenizer.bin \
  https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin
```

### Launch Vulcan Studio Web UI + OpenAI API

```bash
# Llama-3.1-8B (8 GB cards)
python3 amd-bridge/tools/vulcan-chat.py \
  --engine llama31 \
  --model amd-bridge/models/gpt-4o-distil-Llama-3.1-8B-Instruct-PaperWitch-heresy.Q4_K_M.gguf \
  --open

# Mistral-7B-v0.2 (8 GB cards)
python3 amd-bridge/tools/vulcan-chat.py \
  --engine mistral7b \
  --model /path/to/your-mistral-7b-v0.2.Q4_K_M.gguf \
  --open

# Qwen3-4B (4 GB and 8 GB cards)
python3 amd-bridge/tools/vulcan-chat.py \
  --engine qwen3 \
  --model amd-bridge/models/Qwen_Qwen3-4B-Q4_0.gguf \
  --open
```

Or via `make`:
```bash
make chat ENGINE=llama31 MODEL=/path/to/your-model.Q4_K_M.gguf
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
  macOS clears PCI memory/bus-master bits during sleep. Just re-run:
  ```bash
  make unlock
  ```
  `vulcan-unlock.sh` re-enables PCI decoding, resets any stuck command processor state, and restores clocks — **no reboot or eGPU power cycle needed**.

- **GPU hung while developing a custom GCN3 shader?**
  Run `./scripts/vulcan-unlock.sh --reset --safe`. Software `resetproof` recovers the GPU in ~8 seconds.

- **MC training fails or reports wrong VRAM size?**
  Delete `amd-bridge/vbios-live.bin` (if copied from another card), power-cycle the eGPU once, and re-run `make unlock` so `dump-rom` reads your physical card's exact SPI ROM (GDDR5 memory timings differ between Samsung, Hynix, Elpida, and Micron chips).

- **`IOServiceOpen failed` when running a custom `libvulcan` C program?**
  Make sure `systemextensionsctl list` shows `[activated enabled]` and that you codesigned your binary with the DriverKit userclient entitlement:
  ```bash
  codesign --force --sign - --entitlements amd-bridge/host/VulcanAMDBridge.entitlements.plist ./your_binary
  ```
  Running `make all` handles this automatically for all built-in tools and `examples/hello-gcn3`.

- **`Unsupported tensor ... type N` when loading a GGUF?**
  You downloaded a quantization not implemented by that engine. Check the table in [Section 5](#5-download-a-model--run-vulcan-studio--openai-api) (`llama31`/`mistral7b` need `Q4_K_M`/`Q4_0`/`Q6_K`; `qwen3` needs `Q4_0`/`Q4_1`, **not** `Q4_K_M`).

---

## 7. Uninstalling & Restoring Full macOS Security

If you ever want to remove Vulcan and put your Mac completely back to **Full Security** (so all Mac App Store & iOS apps work normally again):

1. **Deactivate and remove the DriverKit extension:**
   ```bash
   /Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge deactivate
   sudo rm -rf /Applications/VulcanAMDBridge.app
   sudo systemextensionsctl developer off
   ```
2. **Clear the AMFI boot argument:**
   ```bash
   sudo nvram boot-args=""
   ```
   *(If you had other custom `boot-args` before Vulcan, remove only `amfi_get_out_of_my_way=1` instead of clearing the whole variable.)*
3. **Re-enable SIP & Full Security in macOS Recovery:**
   - Shut down your Mac, hold the power button until **Loading startup options** appears → **Options → Continue**.
   - Open **Utilities → Terminal** and run:
     ```bash
     csrutil enable
     ```
   - Open **Utilities → Startup Security Utility**, select your startup disk, click **Security Policy…**, choose **Full Security**, and authenticate.
   - Reboot. Every Mac App Store & iOS app will open normally again.
