# Vulcan — Bare-Metal AMD Polaris (RX 470/480/570/580) Compute & LLM Runtime for Apple Silicon

**Here is the honest deal — what you get, and what it actually takes:** Vulcan turns a ~$50 2016 AMD Radeon **RX 470 / RX 480 / RX 570 / RX 580** (`Polaris 10`, PCI `1002:67df`) inside a Thunderbolt 3/4 eGPU enclosure into a **170.7 GB/s GDDR5, 1.63 TFLOP/s** bare-metal compute and LLM box on **Apple Silicon macOS** — running 7B–8B LLMs at **22–23 tok/s decode and 100 tok/s prefill** with an 8,192-token FP16 FlashAttention KV cache, using **~0 MiB of your Mac's RAM**, zero kernel extensions (`kext`), zero macOS AMD graphics drivers, and zero third-party dependencies, complete with a local chat UI and an OpenAI-compatible `/v1` API. **Now the catches up front:** (1) It is **compute-only** — HDMI/DisplayPort outputs on the card stay black; macOS WindowServer does not use it. (2) You need a powered Thunderbolt 3/4 eGPU enclosure, a real 40 Gbps Thunderbolt/USB4 cable (not a USB-C charging cable), and the full **Xcode.app** (~10+ GB) to build the DriverKit extension. (3) **The big macOS security tradeoff:** unless you have a paid Apple Developer account with Apple's gated `PCIDriverKit` entitlement, running the free ad-hoc DriverKit extension requires booting into macOS Recovery to **disable SIP (`csrutil disable`) and set `amfi_get_out_of_my_way=1`**. On Apple Silicon, turning SIP off puts that macOS volume into **Permissive Security**, which **breaks apps you installed from the Mac App Store (and iOS apps on Mac)** with a Recovery Security Policy popup. Normal apps you downloaded off the internet (`.dmg`s, Homebrew Casks, CLI tools) keep working fine. **Do not do this on a work or MDM-managed Mac** — and see [Living With (or Working Around) the Mac App Store Warning](#living-with-or-working-around-the-mac-app-store-warning) below before you flip anything.

> Hardware deep-dive: **[Breaking the Thunderbolt Tax — Experiment Report](experiment/REPORT.md)** · Full step-by-step setup & uninstall guide: **[docs/SETUP.md](docs/SETUP.md)**

---

## Verified Benchmarks (Apple M4 MacBook Air + RX 470 8 GB over Thunderbolt 3)

| Workload (RX 470 @ 1126 MHz SCLK / 1750 MHz MCLK) | Measured Performance | Notes |
|---|---|---|
| **Raw GDDR5 Streaming Bandwidth** (`vulcan-bw`) | **170.7 GB/s** peak (`164.5 GB/s` avg) | 256 MiB coalesced `flat_load_dwordx4` (beats M4 Air's ~120 GB/s unified bus) |
| **64-Lane Burst Q8_0 / Q4_K Decode GEMV** | **146.8 GB/s** (`Q8_0`) · **124.5 GB/s** (`Q4_K`) | 4-row reuse + double-buffered `x` prefetch + `v_cvt_f32_ubyte0..3` (86% of GDDR5 peak) |
| **Batched 2-Row LDS Q4_K Prefill GEMM** | **1.628 TFLOP/s** | 32 rows/WG, hoisted DPP8 LDS `sum_x`, bank-conflict-free 17 KiB LDS tile |
| **Llama-3.1-8B (`PaperWitch-heresy` abliterated, `Q4_K_M`, 5.30 GiB)** | **100.1 tok/s** prefill · **22.14 tok/s** decode | 8,192-tok FP16 FlashAttention KV, **6.1 s** parallel load, `118.7 GB/s` eff. BW |
| **Mistral-7B-v0.2 (`heretic` abliterated, `Q4_K_M`, 4.68 GiB)** | **100.2 tok/s** prefill · **23.33 tok/s** decode | 8,192-tok FP16 FlashAttention KV + prefix reuse, **7.0 s** parallel load |
| **Qwen3-4B** (`Q4_0`, 2.34 GiB VRAM) | **33.32 tok/s** decode | `7.75×` faster than 8-core M4 CPU (`max\|GPU-CPU\| = 0.00004`); fits 4 GB cards |
| **stories15M** (`FP32`, 58 MiB VRAM) | **1,445.5 tok/s** (`0.69 ms/tok`) | 1-doorbell full-GPU execution, `0` VM faults |
| **SDMA0 Host RAM ↔ GDDR5 DMA** | **1,934 MB/s** up · **1,888 MB/s** down | Zero-copy Apple DART IOMMU shared memory (`PTE = 0x77`) |
| **Thunderbolt Per-Token Control Overhead** | **0.057–0.073 ms / token (<0.16%)** | Entire 32/36-layer forward pass triggered by ONE 4-byte MMIO doorbell write |

### A Note on the Models We Benchmarked (and a Shout-Out to Heretic)

Full transparency: the 7B and 8B models we actually ran and benchmarked above were **not** stock base Meta/Mistral weights — they were **abliterated [Heretic](https://github.com/p-e-w/heretic) models** (`gpt-4o-distil-Llama-3.1-8B-Instruct-PaperWitch-heresy.Q4_K_M.gguf` and `mistral-7b-instruct-v0.2-heretic.Q4_K_M.gguf`). The Vulcan GGUF engine itself doesn't care what's inside the weights — any standard Llama-3.1-8B, Mistral-7B-v0.2, or Qwen3-4B GGUF in a supported quant runs at the exact same speed — so bring whatever weights you like.

If you're into running uncensored local models on hardware you actually own, go check out **[Heretic (`p-e-w/heretic`)](https://github.com/p-e-w/heretic)** — the open-source, training-free directional ablation ("abliteration") tool that uses Optuna to strip refusals while keeping model intelligence intact. Its creator, **Philipp Emanuel Weidmann (`p-e-w`)**, recently passed away. He built something genuinely remarkable and gave it away to the community for free — rest in peace, `p-e-w`, and thank you.

---

## Living With (or Working Around) the Mac App Store Warning

When you run `csrutil disable` + `amfi_get_out_of_my_way=1` on Apple Silicon, macOS switches that volume's Secure Enclave `LocalPolicy` to **Permissive Security**. Under Permissive Security, Apple's FairPlay DRM refuses to decrypt Mac App Store / iOS apps and throws:

> *"To open this app, you'll need to start up your Mac from macOS Recovery and change the Security Policy to Full Security or Reduced Security."*

There is **no Terminal hack** to force FairPlay DRM to run under Permissive Security — it's enforced by the Secure Enclave. Regular internet `.dmg` / `.pkg` / Homebrew Cask apps do **not** use FairPlay DRM and keep working normally. Here are the **3 real workarounds that actually work**:

1. **Best zero-compromise setup — Dual-boot a second macOS APFS volume on the same SSD:** Apple Silicon's Security Policy (`Full` vs `Reduced` vs `Permissive`) is **per-APFS-volume**, not machine-wide. Open **Disk Utility → click `+` (Add APFS Volume)** (it shares your SSD's free space dynamically — no fixed partition resizing), install macOS onto that second volume, and disable SIP / AMFI **only on the Vulcan volume**. Your daily-driver macOS stays at **100% Full Security** with every App Store app, iOS app, and Apple Pay working untouched. Hold the power button at boot whenever you want to switch.
2. **Quickest single-volume workaround — Replace App Store apps with direct `.dmg` or Homebrew Cask builds:** Most popular Mac apps (Slack, Discord, Tailscale, VS Code, Bitwarden, Obsidian, Raycast, Chrome, Xcode via `developer.apple.com` / `xcodes`) distribute non-App-Store `.dmg` or `brew install --cask` versions that don't use FairPlay DRM and run completely fine with SIP off.
3. **The permanent fix — Signed & notarized DriverKit build (keeps SIP ON + Full Security):** With a paid Apple Developer Program account and Apple's `com.apple.developer.driverkit.transport.pci` entitlement, `VulcanAMDBridge.app` runs under **100% Full Security with SIP enabled** and breaks zero App Store apps. See **[docs/SETUP.md](docs/SETUP.md#option-b-signed-build-with-your-own-apple-developer-team)** — and if you have an Apple Developer org with PCI DriverKit approval and want to help ship a notarized community build, please open an issue!

---

## Quickstart (Clean Clone to Live Chat)

> **Step 0 is required once per Mac:** Before `make unlock` will work, you must build and activate the `PCIDriverKit` bridge (`VulcanAMDBridge.app`). Follow **[docs/SETUP.md](docs/SETUP.md)** for the full walkthrough (Recovery Mode, full Xcode check, PCI check, model downloads, and clean uninstall/re-secure steps).

```bash
# 0. One-time DriverKit install (requires full Xcode.app + SIP disabled + AMFI dev boot-arg; see docs/SETUP.md)
./amd-bridge/scripts/activate-local-dev.sh

# 1. Fetch & SHA-256 verify official AMD Polaris 10 microcode from upstream linux-firmware
make firmware

# 2. Compile & codesign all C tools and libvulcan examples
make all

# 3. Wake the cold GPU over Thunderbolt, dump your card's SPI VBIOS, initialize GDDR5/clocks
#    (Use `./scripts/vulcan-unlock.sh --safe` if you have a 4 GB card or want cooler 1019/1500 MHz clocks)
make unlock

# 4. Run the standalone libvulcan SAXPY compute test (1M floats) + 256 MiB GDDR5 bandwidth check
make verify

# 5. Launch Vulcan Studio web UI + OpenAI-compatible API (http://127.0.0.1:8765)
#    (See docs/SETUP.md Section 5 for exact model download commands & supported quants!)
python3 amd-bridge/tools/vulcan-chat.py --engine llama31 --model /path/to/your-model.Q4_K_M.gguf --open
```

> **Quantization gotcha:** `llama31` and `mistral7b` support `Q4_K_M`, `Q4_0`, and `Q6_K` (requires an **8 GB** card). `qwen3` supports **`Q4_0` / `Q4_1` only — NOT `Q4_K_M`** (fits both **4 GB** and **8 GB** cards). See [docs/SETUP.md](docs/SETUP.md#5-download-a-model--run-vulcan-studio--openai-api) for copy-pasteable download commands.

### Use via OpenAI API (Open WebUI, Cursor, Python `openai` SDK, `curl`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="vulcan")
resp = client.chat.completions.create(
    model="vulcan",
    messages=[{"role": "user", "content": "Why does dedicated GDDR5 beat Thunderbolt latency?"}],
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## Architecture (3 Clean Layers)

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 3: Vulcan Studio & Inference Engines                             │
│    amd-bridge/tools/vulcan-chat.py    Web UI + OpenAI /v1 API (SSE)     │
│    amd-bridge/tools/vulcan-{mistral,qwen,llama}.c   GCN3 GGUF engines   │
├─────────────────────────────────────────────────────────────────────────┤
│  Layer 2: libvulcan — Single-Header C11 Compute Runtime                 │
│    include/vulcan.h                   vulcan_open / sdma / dispatch     │
│    examples/hello-gcn3.c              Standalone 1M-float SAXPY example │
├─────────────────────────────────────────────────────────────────────────┤
│  Layer 1: vulcan-dext — Apple Silicon PCIDriverKit Bridge & Bring-Up    │
│    amd-bridge/dext/ & host/           BAR0/BAR5 MMIO + Apple DART DMA   │
│    scripts/vulcan-unlock.sh           VBIOS ATOM -> SMC -> GART -> Ring │
└─────────────────────────────────────────────────────────────────────────┘
```

1. **`vulcan-dext` (`amd-bridge/dext/`, `amd-bridge/host/`)**: Userspace Apple `PCIDriverKit` extension mapping PCIe BAR0/BAR5 and a persistent 4 MiB coherent Apple DART/IOMMU DMA buffer (`IOBufferMemoryDescriptor` + `IODMACommand`), shared zero-copy with userspace via `IOConnectMapMemory64`.
2. **`libvulcan` ([include/vulcan.h](include/vulcan.h))**: Drop-in single-header C11 compute API (`vulcan_open`, `vulcan_sdma_upload`, `vulcan_sdma_download`, `vulcan_upload_shader`, `vulcan_dispatch`, `vulcan_barrier`, `vulcan_submit_and_wait`, `vulcan_read_health`). Designed so contributors can build Tinygrad `AM-macOS`, `ggml-vulcan` (`llama.cpp`), or custom GCN3 compute kernels directly on top.
3. **`vulcan-infer` + `vulcan-studio` (`amd-bridge/tools/`)**: Hand-assembled GCN3 (`gfx803`) transformer engines (64-lane burst `Q4_K`/`Q4_0`/`Q8_0` GEMV, 2-row LDS-hoisted `GEMM8` prefill, single-pass FP16 FlashAttention up to **8,192-token context**, RoPE, SwiGLU) + zero-dependency Python chat UI and **OpenAI-compatible `/v1/models` & `/v1/chat/completions`** server.

### Build Your Own Bare-Metal GCN3 Compute App with `libvulcan`

See [examples/hello-gcn3.c](examples/hello-gcn3.c) for a complete, 140-line SAXPY kernel (`C[i] = alpha * A[i] + B[i]` over 1,048,576 floats) built directly on `include/vulcan.h`:

```c
#include "vulcan.h"

VulcanDevice gpu;
vulcan_open(&gpu);
vulcan_sdma_upload(&gpu, a_mc, host_a, bytes);
uint64_t sh = vulcan_upload_shader(&gpu, 0, gcn3_code, code_dwords);
vulcan_dispatch(&gpu, &dispatch_desc);
vulcan_submit_and_wait(&gpu, 5.0);
vulcan_sdma_download(&gpu, host_c, c_mc, bytes);
vulcan_close(&gpu);
```

Compile and sign with the DriverKit userclient entitlement (macOS requires this entitlement on any binary that calls `vulcan_open()`):

```bash
clang -O3 -Iinclude my_app.c -framework IOKit -framework CoreFoundation -o my_app
codesign --force --sign - --entitlements amd-bridge/host/VulcanAMDBridge.entitlements.plist my_app
```

---

## Reproducing the Hardware Experiment

```bash
make bench
```

Sweeps cold-boot (`300/300 MHz`) through factory (`1126/1750 MHz`) clocks using VBIOS ATOM tables, recording GDDR5 bandwidth, `stories15M`, `Qwen3-4B`, Thunderbolt overhead, and GPU telemetry into [experiment/results.json](experiment/results.json) (analyzed in [experiment/REPORT.md](experiment/REPORT.md)). *(Requires `stories15M.bin`, `tokenizer.bin`, and `Qwen3-4B-Q4_0.gguf` in `amd-bridge/models/` — see [docs/SETUP.md](docs/SETUP.md#5-download-a-model--run-vulcan-studio--openai-api).)*

---

## Contributing & License

Want to help wire up a **Tinygrad `AM-macOS`** backend, **`ggml-vulcan`** for `llama.cpp`, a **notarized Apple Developer build** (so users can keep SIP on!), or additional Polaris/Vega/RDNA GPUs? See **[CONTRIBUTING.md](CONTRIBUTING.md)**.

Released under the **[MIT License](LICENSE)**. AMD Polaris microcode blobs are **not** redistributed in this repository; `scripts/fetch-firmware.sh` downloads and SHA-256 verifies them directly from upstream `linux-firmware` under `LICENSE.amdgpu`.
