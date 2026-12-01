#!/bin/bash
set -euo pipefail
APP=/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge
S="$(cd "$(dirname "$0")" && pwd)"

"$APP" status
"$APP" writeconfig16 0x4 0x6
"$APP" probe

python3 "$S/prove-atom-asic-init.py"
python3 "$S/probe-smc-start.py"
python3 "$S/prove-gart-vm.py"
python3 "$S/prove-load-ucodes.py"
python3 "$S/prove-sdma0-exec.py"
python3 "$S/prove-gfx-cp-ring.py"
python3 "$S/prove-compute-shader.py"
python3 "$S/prove-host-dma-zerocopy.py"
