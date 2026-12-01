# Contributing to Vulcan

Vulcan turns unsupported AMD Polaris eGPUs on Apple Silicon into open, bare-metal compute accelerators — with zero macOS GPU drivers, zero kexts, and a single-header C runtime (`include/vulcan.h`).

Pull requests, hardware test reports, kernel optimizations, and backend integrations are all welcome!

---

## Architecture Map (Where to Hack)

| Layer | Files | Purpose |
|---|---|---|
| **1. DriverKit Bridge (`vulcan-dext`)** | `amd-bridge/dext/`, `amd-bridge/host/` | `PCIDriverKit` PCIe BAR0/BAR5 MMIO + Apple DART zero-copy 4 MiB coherent DMA |
| **2. Bring-Up & Clock Unlock** | `scripts/vulcan-unlock.sh`, `amd-bridge/scripts/`, `amd-bridge/tools/{dump-rom,atom-hw,atom-cmd}.c` | Authentic SPI VBIOS dump, ATOM `ASIC_Init` & clock tables, SMC, GART/VM, 9 IP microcodes |
| **3. Core Compute Runtime (`libvulcan`)** | `include/vulcan.h`, `examples/hello-gcn3.c` | Single-header C11 API: device open/close, SDMA0 upload/download, shader upload, Host-RAM `CP_RB0` dispatch, barriers, fences, telemetry |
| **4. Bare-Metal GCN3 LLM Engines** | `amd-bridge/tools/vulcan-{mistral,qwen,llama}.c` & `*-kernels.h` | Hand-assembled `gfx803` shaders (`Q4_K`, `Q4_0`, `Q8_0`, LDS-tiled GEMM8, GQA attention, RoPE, SwiGLU) |
| **5. Studio UI & OpenAI API** | `amd-bridge/tools/vulcan-chat.py` | Zero-dependency Python server with `/v1/models`, `/v1/chat/completions` (SSE + JSON), and live telemetry UI |

---

## High-Impact Community Roadmap

### Performance Optimization Passes (RX 470 / Polaris 10)
1. **Push Decode Closer to GDDR5 Bandwidth Ceiling (`168.9 GB/s`)**:
   - Currently `vulcan-mistral` sustains ~66 GB/s effective weight read bandwidth (`11–12 tok/s` on 7B/8B `Q4_K_M`, `33.3 tok/s` on Qwen3-4B).
   - High-leverage wins: multi-wavefront column splitting (split-K) or 4-row-reuse GEMV with `flat_load_dwordx4` prefetching, plus FP16 KV-cache storage (halves KV VRAM from 1 GiB to 512 MiB and doubles attention memory bandwidth at long context).
2. **Prefill GEMM Tile Scaling (`8×` → `16×` or `32×` Tokens)**:
   - `SH_GEMM8_Q4KM` currently achieves `1.156 TFLOP/s` (`68–74 tok/s` prefill) using `16 KiB` LDS bank-conflict-free tiles. Extending to `M=16` or `M=32` with register blocking (`4×4` accumulator micro-tile) can push toward 2.5–3.5 TFLOP/s on Polaris 10's 32 CUs.
3. **LLVM / Clang GCN3 Kernel Compilation Pipeline**:
   - Replace/supplement hand-assembled hex encodings with `clang --target=amdgcn-amd-amdhsa -mcpu=gfx803` ELF `.text` extraction so contributors can write new kernels in HIP/OpenCL/C and load raw `.text` directly via `vulcan_upload_shader()`.

### Ecosystem Backends Built on `include/vulcan.h`
4. **Tinygrad `AM-macOS` Backend**:
   - Tinygrad's `AM` driver already speaks raw PM4 packets + SDMA0 to AMD GPUs over userspace PCIe. Wiring Tinygrad's `AM` transport to `vulcan_open` / `vulcan_sdma_*` / `CP_RB0` immediately unlocks PyTorch-style training & arbitrary models on Apple Silicon eGPUs!
5. **`llama.cpp` `ggml-vulcan` Backend**:
   - Exposing `libvulcan` buffers and `vulcan_dispatch` as a `ggml_backend_t` would bring day-one support for every GGUF architecture (Llama 3/4, Qwen, DeepSeek, Gemma, Mistral, MoE, Vision) and full speculative decoding.

### Broader AMD Hardware Support
6. **Polaris 10 Variants (RX 480 / RX 570 / RX 580 / RX 590)**:
   - Same `1002:67df` PCI ID; test reports confirming VBIOS/clock unlock across Samsung/Hynix/Micron VRAM revisions are super helpful!
7. **Polaris 11/12 (RX 460 / RX 550 / RX 560) & Vega / RDNA**:
   - Adding PCI match entries to `amd-bridge/dext/Info.plist` and firmware manifests for additional `amdgpu` generations.

---

## Development & PR Checklist

Before opening a PR, please run:

```bash
make clean && make all
make audit
make verify   # if you have an RX 470/570/580 attached
```

Please keep these repository rules intact:
- **Never commit** proprietary AMD firmware `.bin` files, VBIOS dumps (`vbios*.bin`), `.gguf`/`.bin` model weights, compiled binaries, or personal absolute home-directory paths.
- Keep `include/vulcan.h` dependency-free C11 (macOS IOKit + CoreFoundation only).
- Include real hardware measurements (GPU model, clocks, `VM_FAULT`, accuracy `max_err`, and throughput before/after) for any kernel or runtime performance PR.
