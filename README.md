# Vulcan — Bare-Metal AMD Polaris (RX 470/570/580) Compute & LLM Runtime for Apple Silicon

**Vulcan** unlocks unsupported **AMD Radeon RX 470 / RX 570 / RX 580 (Polaris 10 / `gfx803`, PCI `1002:67df`)** eGPUs over Thunderbolt 3/4 on **Apple Silicon macOS** — with **zero kernel extensions (`kext`)**, **zero macOS AMD graphics drivers**, and **zero third-party dependencies**.

It turns a $50 2016 GPU into a **170.7 GB/s GDDR5, 1.63 TFLOP/s** bare-metal compute accelerator that runs **Llama-3.1-8B at 22.1 tok/s** and **Mistral-7B at 23.3 tok/s** (with **100+ tok/s** batched prefill and **8,192-token FP16 FlashAttention KV cache**) entirely in the card's dedicated 8 GiB VRAM — consuming **~0 MiB of host Mac RAM** — while serving a live chat UI and an **OpenAI-compatible `/v1` API**.

> Hardware deep-dive: **[Breaking the Thunderbolt Tax — Experiment Report](experiment/REPORT.md)** · Full installation guide: **[docs/SETUP.md](docs/SETUP.md)**

---

## Verified Benchmarks (Apple M4 MacBook Air + RX 470 8 GB over Thunderbolt 3)

| Workload (RX 470 @ 1126 MHz SCLK / 1750 MHz MCLK) | Measured Performance | Notes |
|---|---|---|
| **Raw GDDR5 Streaming Bandwidth** (`vulcan-bw`) | **170.7 GB/s** peak (`164.5 GB/s` avg) | 256 MiB coalesced `flat_load_dwordx4` (exceeds M4 Air's ~120 GB/s unified bus) |
| **64-Lane Burst Q8_0 / Q4_K Decode GEMV** | **146.8 GB/s** (`Q8_0`) · **124.5 GB/s** (`Q4_K`) | 4-row reuse + double-buffered `x` prefetch + `v_cvt_f32_ubyte0..3` (86% of GDDR5 peak) |
| **Batched 2-Row LDS Q4_K Prefill GEMM** | **1.628 TFLOP/s** | 32 rows/WG, hoisted DPP8 LDS `sum_x`, bank-conflict-free 17 KiB LDS tile |
| **Llama-3.1-8B-Instruct** (`Q4_K_M`, 5.30 GiB VRAM) | **100.1 tok/s** prefill · **22.14 tok/s** decode | 8,192-tok FP16 FlashAttention KV, **6.1 s** parallel load, `118.7 GB/s` eff. BW |
| **Mistral-7B-Instruct-v0.2** (`Q4_K_M`, 4.68 GiB VRAM) | **100.2 tok/s** prefill · **23.33 tok/s** decode | 8,192-tok FP16 FlashAttention KV + prefix reuse, **7.0 s** parallel load |
| **Qwen3-4B** (`Q4_0 + Q8_0`, 2.34 GiB VRAM) | **33.32 tok/s** decode | `7.75×` faster than 8-core M4 CPU (`max\|GPU-CPU\| = 0.00004`) |
| **stories15M** (`FP32`, 58 MiB VRAM) | **1,445.5 tok/s** (`0.69 ms/tok`) | 1-doorbell full-GPU execution, `0` VM faults |
| **SDMA0 Host RAM ↔ GDDR5 DMA** | **1,934 MB/s** up · **1,888 MB/s** down | Zero-copy Apple DART IOMMU shared memory (`PTE = 0x77`) |
| **Thunderbolt Per-Token Control Overhead** | **0.057–0.073 ms / token (<0.16%)** | Entire 32/36-layer forward pass triggered by ONE 4-byte MMIO doorbell write |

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
3. **`vulcan-infer` + `vulcan-studio` (`amd-bridge/tools/`)**: Hand-assembled GCN3 (`gfx803`) transformer engines (lossless `Q4_K` SoA, `Q4_0`, `Q8_0`, 256-thread LDS-tiled `GEMM8`, 4:1 GQA up to 4K context, RoPE, SwiGLU) + zero-dependency Python chat UI and **OpenAI-compatible `/v1/models` & `/v1/chat/completions`** server.

---

## Quickstart (5 Steps from a Clean Clone)

> First time installing the `PCIDriverKit` extension? Follow **[docs/SETUP.md](docs/SETUP.md)** (covers local developer mode with no paid Apple Developer account, as well as custom team signing via `VULCAN_DEXT_BUNDLE_ID`).

```bash
# 1. Fetch & SHA-256 verify official AMD Polaris 10 microcode from linux-firmware
make firmware

# 2. Build & codesign all C tools and libvulcan examples
make all

# 3. Dump your card's SPI VBIOS, initialize GDDR5/SMC/GART/CP, & unlock 1126/1750 MHz clocks
make unlock

# 4. Run the standalone libvulcan SAXPY compute test + 256 MiB GDDR5 bandwidth check
make verify

# 5. Launch Vulcan Studio UI + OpenAI-compatible API (http://127.0.0.1:8765)
python3 amd-bridge/tools/vulcan-chat.py --engine llama31 --model /path/to/model.Q4_K_M.gguf --open
```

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

---

## Reproducing the Hardware Experiment

```bash
make bench
```

Sweeps cold-boot (`300/300 MHz`) through factory (`1126/1750 MHz`) clocks using VBIOS ATOM tables, recording GDDR5 bandwidth, `stories15M`, `Qwen3-4B`, Thunderbolt overhead, and GPU telemetry into [experiment/results.json](experiment/results.json) (analyzed in [experiment/REPORT.md](experiment/REPORT.md)).

---

## Contributing & License

Want to help wire up a **Tinygrad `AM-macOS`** backend, **`ggml-vulcan`** for `llama.cpp`, FP16 KV-cache, or additional Polaris/Vega/RDNA GPUs? See **[CONTRIBUTING.md](CONTRIBUTING.md)**.

Released under the **[MIT License](LICENSE)**. AMD Polaris microcode blobs are **not** redistributed in this repository; `scripts/fetch-firmware.sh` downloads and SHA-256 verifies them directly from upstream `linux-firmware` under `LICENSE.amdgpu`.
