#!/bin/bash
# vulcan-unlock.sh — Repeatable one-command bring-up & clock unlock for
# AMD Radeon RX 470 / RX 570 / RX 580 (Polaris 10, 1002:67df) eGPUs on Apple Silicon.
#
# Usage:
#   ./scripts/vulcan-unlock.sh                  # Full bring-up + 1126 MHz SCLK / 1750 MHz MCLK
#   ./scripts/vulcan-unlock.sh --safe           # Conservative 1019 MHz SCLK / 1500 MHz MCLK
#   ./scripts/vulcan-unlock.sh --reset          # Software resetproof first (no power cycle needed)
#   ./scripts/vulcan-unlock.sh --sclk 1019 --mclk 1750

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BRIDGE="$ROOT/amd-bridge"
SCRIPTS="$BRIDGE/scripts"
TOOLS="$BRIDGE/tools"
APP="/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge"
ENTITLEMENTS="$BRIDGE/host/VulcanAMDBridge.entitlements.plist"

SCLK_MHZ=1126
MCLK_MHZ=1750
DO_RESET=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --safe)  SCLK_MHZ=1019; MCLK_MHZ=1500; shift ;;
    --reset) DO_RESET=1; shift ;;
    --sclk)  SCLK_MHZ="$2"; shift 2 ;;
    --mclk)  MCLK_MHZ="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

echo "================================================================"
echo " VULCAN — AMD Polaris 10 (RX 470/570/580) Apple Silicon Unlocker"
echo " Target clocks: SCLK=${SCLK_MHZ} MHz | MCLK=${MCLK_MHZ} MHz"
echo "================================================================"

# 1. Verify DriverKit bridge app is installed and responding
if [[ ! -x "$APP" ]]; then
  echo "ERROR: $APP not found." >&2
  echo "Install and activate the DriverKit bridge first (see docs/SETUP.md):" >&2
  echo "  ./amd-bridge/scripts/activate-local-dev.sh" >&2
  exit 1
fi
echo "[1/7] Checking DriverKit PCIe bridge (re-enabling MSE/BME if waking from sleep)..."
CMD_VAL=$("$APP" readconfig32 0x04 | awk '{print $NF}')
if [[ $(( CMD_VAL & 0x6 )) -ne 6 ]]; then
  "$APP" writeconfig16 0x04 0x0006 >/dev/null
fi
"$APP" readreg 0x8010 >/dev/null

# 2. Ensure Polaris 10 microcode blobs are present (fetches from linux-firmware if missing)
if [[ ! -f "$BRIDGE/firmware/amdgpu/polaris10_mc.bin" ]]; then
  echo "[1.5/7] Fetching AMD Polaris 10 microcode from upstream linux-firmware..."
  "$ROOT/scripts/fetch-firmware.sh"
fi

# 3. Build & sign native tools if missing
build_tool() {
  local name="$1" src="$2" extra="${3:-}"
  if [[ ! -x "$TOOLS/$name" || "$src" -nt "$TOOLS/$name" ]]; then
    echo "      Compiling & signing $name..."
    clang -O3 -Wall -framework IOKit -framework CoreFoundation -lm $extra -o "$TOOLS/$name" "$src"
    codesign --force --sign - --entitlements "$ENTITLEMENTS" "$TOOLS/$name" >/dev/null 2>&1
  fi
}
build_tool dump-rom "$TOOLS/dump-rom.c"
build_tool atom-hw "$TOOLS/atom-hw.c" "-I$TOOLS/fake_include"
build_tool atom-cmd "$TOOLS/atom-cmd.c" "-I$TOOLS/fake_include"
build_tool vulcan-bw "$TOOLS/vulcan-bw.c"
build_tool vulcan-llama "$TOOLS/vulcan-llama.c"
build_tool vulcan-qwen "$TOOLS/vulcan-qwen.c" "-pthread"
build_tool vulcan-mistral "$TOOLS/vulcan-mistral.c" "-pthread"

# 3. Dump this card's authentic SPI VBIOS if not already cached
if [[ ! -f "$BRIDGE/vbios-live.bin" ]]; then
  echo "[2/7] Dumping this card's authentic SPI VBIOS to amd-bridge/vbios-live.bin..."
  "$TOOLS/dump-rom" "$BRIDGE/vbios-live.bin"
else
  echo "[2/7] Using cached card VBIOS: $BRIDGE/vbios-live.bin"
fi

# 4. Software reset when requested, waking from sleep, or re-initializing an already-live GPU
CP_ME_CNTL=$("$APP" readreg 0x86d8 | awk '{print $NF}')
CP_STAT=$("$APP" readreg 0x8680 | awk '{print $NF}')
if [[ "$DO_RESET" -eq 1 || "$CP_ME_CNTL" == "0x00000000" || "$CP_ME_CNTL" == "0x0" || ( "$CP_STAT" != "0x00000000" && "$CP_STAT" != "0x0" ) ]]; then
  echo "[3/7] Running software resetproof + CP soft-reset (clean re-init)..."
  "$APP" resetproof >/dev/null
  "$APP" writereg 0x86d8 0x15000000 >/dev/null
  "$APP" writereg 0x8020 0x00000003 >/dev/null
  sleep 0.05
  "$APP" writereg 0x8020 0x00000000 >/dev/null
  sleep 0.05
else
  echo "[3/7] Cold/idle GPU detected — skipping resetproof (pass --reset to force)"
fi

# 5. Bring up ATOM ASIC_Init, SMC, GART/VM, all 9 IP microcodes, SDMA0, CP RB0, Compute
echo "[4/7] Running ATOM ASIC_Init + SMC + GART/VM + 9 IP ucodes..."
python3 "$SCRIPTS/prove-atom-asic-init.py" >/dev/null
# Auto-detect whether SMC firmware is already booted (phase2-only if SMU_PASS=1, else full load)
if ! python3 "$SCRIPTS/probe-smc-start.py" --phase2-only >/dev/null 2>&1; then
  python3 "$SCRIPTS/probe-smc-start.py" >/dev/null
fi
python3 "$SCRIPTS/prove-gart-vm.py" >/dev/null
python3 "$SCRIPTS/prove-load-ucodes.py" >/dev/null

echo "[5/7] Bringing up SDMA0, GFX CP RB0, 64-lane GCN3 compute, and zero-copy DART DMA..."
python3 "$SCRIPTS/prove-sdma0-exec.py" >/dev/null
python3 "$SCRIPTS/prove-gfx-cp-ring.py" >/dev/null
python3 "$SCRIPTS/prove-compute-shader.py" >/dev/null
python3 "$SCRIPTS/prove-host-dma-zerocopy.py" >/dev/null

# 6. Unlock SCLK and MCLK via this card's VBIOS ATOM SetEngineClock (0x0a) & SetMemoryClock (0x0b)
echo "[6/7] Unlocking clocks via ATOM BIOS (SCLK=${SCLK_MHZ} MHz, MCLK=${MCLK_MHZ} MHz)..."
"$TOOLS/atom-cmd" 0 0x0a "$((SCLK_MHZ * 100))" >/dev/null
"$TOOLS/atom-cmd" 0 0x0b "$((MCLK_MHZ * 100))" >/dev/null

# 7. Verify live GDDR5 streaming bandwidth + zero-fault idle health
echo "[7/7] Verifying live GDDR5 streaming bandwidth & GPU health..."
"$TOOLS/vulcan-bw"

echo ""
echo "VULCAN UNLOCK COMPLETE. Ready for bare-metal GCN3 compute & live LLM inference!"
echo "  libvulcan SAXPY Proof:  make verify"
echo "  Llama-3.1-8B Chat/API:  python3 $TOOLS/vulcan-chat.py --engine llama31 --model /path/to/model.Q4_K_M.gguf --open"
echo "  Mistral-7B Chat/API:    python3 $TOOLS/vulcan-chat.py --engine mistral7b --model /path/to/model.Q4_K_M.gguf --open"
echo "  Qwen3-4B Chat/API:      python3 $TOOLS/vulcan-chat.py --engine qwen3 --model /path/to/Qwen3-4B-Q4_0.gguf --open"
echo "  Full Experiment Suite:  python3 $ROOT/experiment/run-experiment.py"
