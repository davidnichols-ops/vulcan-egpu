<p align="center">
  <img src="docs/assets/vulcan-hero.svg" alt="Vulcan — Bare-Metal AMD Polaris Compute &amp; LLM Runtime for Apple Silicon" width="100%" />
</p>

<p align="center">
  <a href="#the-honest-deal">The Honest Deal</a> &nbsp;·&nbsp;
  <a href="#the-mac-app-store-warning--workarounds">App Store</a> &nbsp;·&nbsp;
  <a href="#verified-benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="docs/SETUP.md"><strong>Setup Guide</strong></a> &nbsp;·&nbsp;
  <a href="experiment/REPORT.md">Report</a>
</p>

---

## The Honest Deal

**Vulcan** turns a ~$50 2016 **AMD Radeon RX 470 / RX 480 / RX 570 / RX 580** (`Polaris 10`, PCI `1002:67df`) inside a Thunderbolt 3/4 eGPU enclosure into a bare-metal compute and LLM box for **Apple Silicon macOS** — with zero kernel extensions (`kext`), zero macOS AMD graphics drivers, and zero third-party dependencies.

Before you clone anything, here is the full trade — **what you get** and **what it actually takes**:

| What You Get | What It Actually Takes (No Sugar-Coating) |
|---|---|
| **170.7 GB/s GDDR5** & **1.63 TFLOP/s** bare-metal GCN3 compute over Thunderbolt 3/4 | **Compute-only** — HDMI & DisplayPort on the card stay black; macOS WindowServer does not touch it |
| **22–23 tok/s** decode & **100 tok/s** prefill on 7B–8B LLMs with **8,192-tok FP16 FlashAttention** | **Specific hardware** — RX 470/480/570/580 (`1002:67df`), powered TB3/4 enclosure, real 40 Gbps TB3/4 cable *(not a USB-C charge cable)* |
| **~0 MiB of host Mac RAM used** — weights + KV cache live 100% in dedicated VRAM | **Full `Xcode.app` (~10+ GB)** — Apple only ships `DriverKit.sdk` and `iig` inside full Xcode, not Command Line Tools |
| **Local Chat UI + OpenAI `/v1` API** (Open WebUI, Cursor, Python SDK, `curl`) + single-header C11 `libvulcan` | **SIP off + AMFI dev flag** *(free mode)* — requires macOS Recovery (`csrutil disable` + `amfi_get_out_of_my_way=1`), which puts Apple Silicon into **Permissive Security** and **breaks Mac App Store & iOS apps** *(normal internet `.dmg` / Homebrew apps keep working fine)*. **Do not do this on a work/MDM Mac.** |

---

## The Mac App Store Warning & Workarounds

> [!WARNING]
> **Why App Store apps break in free mode:** Disabling SIP on Apple Silicon drops that macOS volume's Secure Enclave `LocalPolicy` into **Permissive Security**. Apple's FairPlay DRM intentionally refuses to decrypt **Mac App Store & iOS apps** under Permissive Security, popping up:
>
> *"To open this app, you'll need to start up your Mac from macOS Recovery and change the Security Policy to Full Security or Reduced Security."*
>
> There is **no Terminal bypass** for FairPlay while in Permissive Security. Apps downloaded directly off the internet (`.dmg`, `.pkg`, Homebrew Cask, CLI tools) do **not** use FairPlay DRM and keep working normally.

Here are the **3 real workarounds** that actually work:

| Workaround | How It Works | Tradeoff |
|---|---|---|
| **1. Dual-boot a second APFS volume** *(Recommended)* | Apple Silicon's Security Policy is **per-volume**, not machine-wide. Click `+` in **Disk Utility** to add a second APFS volume (shares SSD free space dynamically), install macOS on it, and disable SIP **only on the Vulcan volume**. | Your daily-driver macOS stays at **100% Full Security** — every App Store app, iOS app, and Apple Pay works untouched. Just hold the power button at boot to switch. |
| **2. Swap App Store apps for `.dmg` / Homebrew Cask** | Delete the Mac App Store build and install the direct `.dmg` or `brew install --cask <app>` version (works for Slack, Discord, Tailscale, VS Code, Obsidian, Bitwarden, Xcode via `developer.apple.com`, etc.). | Quickest single-volume setup; only truly App-Store-exclusive / iOS-only apps stay blocked. |
| **3. Signed & notarized DriverKit build** | Build with a paid Apple Developer Program account + Apple's `com.apple.developer.driverkit.transport.pci` entitlement ([Option B in `docs/SETUP.md`](docs/SETUP.md#option-b-signed-build-with-your-own-apple-developer-team)). | **100% Full Security with SIP ON**, zero App Store breakage. *(Have an Apple Developer org with PCI DriverKit approval and want to help ship a notarized community build? Open an issue!)* |

---

## Verified Benchmarks

<p align="center">
  <img src="docs/assets/vulcan-benchmarks.svg" alt="Vulcan Verified Hardware Benchmarks on Apple M4 Air + RX 470 8GB" width="100%" />
</p>

Measured on an **Apple M4 MacBook Air (16 GiB)** connected over Thunderbolt 3 to an **AMD Radeon RX 470 8 GB** (`1126 MHz` SCLK / `1750 MHz` MCLK):

| Workload | Measured Result | Key Detail |
|---|---:|---|
| **Raw GDDR5 Streaming** (`vulcan-bw`) | **170.7 GB/s** peak | `164.5 GB/s` avg over 256 MiB (beats M4 Air's ~120 GB/s unified bus) |
| **64-Lane Burst Decode GEMV** | **146.8 GB/s** (`Q8_0`) | `124.5 GB/s` (`Q4_K`) · 4-row reuse + `v_cvt_f32_ubyte0..3` (86% of peak) |
| **Batched 2-Row LDS Prefill GEMM** | **1.628 TFLOP/s** | 32 rows/WG, hoisted DPP8 LDS `sum_x`, bank-conflict-free 17 KiB tile |
| **Llama-3.1-8B** (`PaperWitch-heresy`, `Q4_K_M`, 5.30 GiB) | **100.1** prefill · **22.14 tok/s** decode | 8,192-tok FP16 FlashAttention KV · **6.1 s** parallel load · `118.7 GB/s` eff. BW |
| **Mistral-7B-v0.2** (`heretic`, `Q4_K_M`, 4.68 GiB) | **100.2** prefill · **23.33 tok/s** decode | 8,192-tok FP16 FlashAttention KV + prefix reuse · **7.0 s** parallel load |
| **Qwen3-4B** (`Q4_0`, 2.34 GiB) | **33.32 tok/s** decode | **7.75×** faster than 8-core M4 CPU (`max\|GPU−CPU\| = 0.00004`) · fits 4 GB cards |
| **stories15M** (`FP32`, 58 MiB) | **1,445.5 tok/s** | `0.69 ms/tok` · 1-doorbell full-GPU pass · `0` VM faults |
| **SDMA0 Host ↔ GDDR5 DMA** | **1,934 MB/s** up · **1,888** down | Zero-copy Apple DART IOMMU shared memory (`PTE = 0x77`) |
| **Thunderbolt Control Overhead** | **0.057–0.073 ms / tok** | `<0.16%` of decode time — entire 32/36-layer pass via ONE 4-byte MMIO doorbell |

> [!NOTE]
> **Full transparency on the models & a shout-out to [Heretic](https://github.com/p-e-w/heretic):**
> The 7B and 8B models we actually ran above were **not** stock base Meta/Mistral weights — they were **abliterated Heretic models** (`gpt-4o-distil-Llama-3.1-8B-Instruct-PaperWitch-heresy.Q4_K_M.gguf` and `mistral-7b-instruct-v0.2-heretic.Q4_K_M.gguf`). The Vulcan GGUF engine itself is completely weight-agnostic, so any standard Llama-3.1-8B, Mistral-7B-v0.2, or Qwen3-4B GGUF in a supported quant runs at the exact same speed.
>
> If you care about running uncensored local models on hardware you actually own, go check out **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** — the open-source, training-free abliteration tool that uses Optuna to strip refusals while preserving intelligence. Its creator, **Philipp Emanuel Weidmann (`p-e-w`)**, recently passed away. He built something extraordinary and gave it to the community for free — rest in peace, `p-e-w`, and thank you.

---

## Quickstart

> [!IMPORTANT]
> **First time on this Mac?** Step `0` installs the DriverKit bridge (`/Applications/VulcanAMDBridge.app`) and requires full `Xcode.app` plus the one-time Recovery Mode setup. Follow **[docs/SETUP.md](docs/SETUP.md)** for the full walkthrough, model downloads, and clean uninstall/re-secure instructions.

```bash
# 0. One-time DriverKit install (full Xcode.app + SIP off + AMFI dev boot-arg; see docs/SETUP.md)
./amd-bridge/scripts/activate-local-dev.sh

# 1. Download & SHA-256 verify official AMD Polaris 10 microcode from linux-firmware
make firmware

# 2. Compile & codesign all C tools and libvulcan examples
make all

# 3. Wake the cold GPU over Thunderbolt: dump SPI VBIOS, train GDDR5, boost clocks
#    (Have a 4 GB card or want cooler 1019/1500 MHz clocks? Run `./scripts/vulcan-unlock.sh --safe`)
make unlock

# 4. Run the 1M-float SAXPY compute proof + 256 MiB GDDR5 bandwidth check
make verify

# 5. Launch Vulcan Studio web UI + OpenAI-compatible /v1 API (http://127.0.0.1:8765)
python3 amd-bridge/tools/vulcan-chat.py --engine llama31 --model /path/to/model.Q4_K_M.gguf --open
```

### Supported Engines, Quantizations & VRAM

| `--engine` | Supported Quants | Min VRAM | Notes |
|---|---|---|---|
| `llama31` | **`Q4_K_M`**, `Q4_0`, `Q6_K` | **8 GB** | Llama-3.1-8B · 8K FP16 FlashAttention |
| `mistral7b` | **`Q4_K_M`**, `Q4_0`, `Q6_K` | **8 GB** | Mistral-7B-Instruct-v0.2 · 8K FP16 FlashAttention |
| `qwen3` | **`Q4_0`**, `Q4_1` **only** | **4 GB+** | **Do NOT download `Q4_K_M`** for `qwen3` — use `Q4_0` |
| `stories15m` | `FP32` (`.bin`) | **4 GB+** | Karpathy `llama2.c` 15M · 1,445 tok/s smoke test |

> [!TIP]
> Need copy-pasteable `hf download` / `curl` commands for all four engines? Jump to **[Section 5 of docs/SETUP.md](docs/SETUP.md#5-download-a-model--run-vulcan-studio--openai-api)**.

### Connect Any OpenAI-Compatible Client

Point **Open WebUI**, **Cursor**, `curl`, or the Python `openai` SDK at `http://127.0.0.1:8765/v1`:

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

## Architecture

```mermaid
flowchart TB
    L3["<b>Layer 3 · Vulcan Studio &amp; Inference Engines</b><br/>vulcan-chat.py (Web UI + OpenAI /v1 SSE) · vulcan-{mistral,qwen,llama}.c<br/><i>Hand-assembled GCN3 kernels: 64-lane Q4_K/Q8_0 GEMV · LDS GEMM8 · 8K FP16 FlashAttention</i>"]
    L2["<b>Layer 2 · libvulcan (Single-Header C11 Runtime)</b><br/>include/vulcan.h · examples/hello-gcn3.c<br/><i>vulcan_open · sdma_upload/download · upload_shader · dispatch · barrier · submit_and_wait</i>"]
    L1["<b>Layer 1 · vulcan-dext (Apple Silicon PCIDriverKit Bridge)</b><br/>amd-bridge/dext &amp; host · scripts/vulcan-unlock.sh<br/><i>BAR0/BAR5 MMIO · Zero-copy 4 MiB Apple DART DMA · VBIOS ATOM → SMC → GART → CP Ring</i>"]
    HW[("<b>AMD Polaris 10 eGPU (RX 470 / 480 / 570 / 580)</b><br/>Thunderbolt 3/4 · PCI 1002:67df · 4–8 GiB GDDR5 @ 170.7 GB/s")]

    L3 --> L2 --> L1 --> HW
```

1. **`vulcan-dext` (`amd-bridge/dext/`, `amd-bridge/host/`)** — Userspace Apple `PCIDriverKit` extension mapping PCIe BAR0/BAR5 and a persistent 4 MiB coherent Apple DART/IOMMU DMA buffer shared zero-copy via `IOConnectMapMemory64`.
2. **`libvulcan` ([include/vulcan.h](include/vulcan.h))** — Drop-in single-header C11 compute API designed so contributors can build Tinygrad `AM-macOS`, `ggml-vulcan` (`llama.cpp`), or custom GCN3 kernels directly on top.
3. **`vulcan-infer` + `vulcan-studio` (`amd-bridge/tools/`)** — Hand-assembled `gfx803` transformer engines (64-lane burst `Q4_K`/`Q4_0`/`Q8_0` GEMV, 2-row LDS-hoisted `GEMM8`, single-pass FP16 FlashAttention up to **8,192 tokens**) plus a zero-dependency Python chat UI and OpenAI `/v1` server.

<details>
<summary><strong>Write your own bare-metal GCN3 compute app with <code>libvulcan</code> (click to expand)</strong></summary>

See [examples/hello-gcn3.c](examples/hello-gcn3.c) for a complete 140-line SAXPY kernel (`C[i] = alpha * A[i] + B[i]` over 1,048,576 floats) built directly on [include/vulcan.h](include/vulcan.h):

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

</details>

---

## Hardware Experiment, Contributing & License

- **Reproduce the clock-scaling & CPU-vs-GPU experiment:** Run `make bench` (requires `stories15M.bin`, `tokenizer.bin`, and `Qwen3-4B-Q4_0.gguf` in `amd-bridge/models/`). Sweeps `300/300 MHz` through `1126/1750 MHz` into [experiment/results.json](experiment/results.json), analyzed in [experiment/REPORT.md](experiment/REPORT.md).
- **Contribute:** Want to wire up a **Tinygrad `AM-macOS`** backend, **`ggml-vulcan`** for `llama.cpp`, a **notarized Apple Developer build** (so users can keep SIP on!), or additional Polaris / Vega / RDNA cards? Check **[CONTRIBUTING.md](CONTRIBUTING.md)**.
- **License:** Released under the **[MIT License](LICENSE)**. AMD Polaris microcode blobs are **not** redistributed in git; `scripts/fetch-firmware.sh` downloads and SHA-256 verifies them directly from upstream `linux-firmware` under `LICENSE.amdgpu`.
