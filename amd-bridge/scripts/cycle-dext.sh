#!/bin/bash
set -euo pipefail
APP=/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge
# Controlled DriverKit off/on cycle for cold-start hardware experiments. This
# avoids manual sudo kills in normal iteration; macOS may still require approval.
"$APP" deactivate || true
sleep 2
"$APP" activate
sleep 2
# A fresh PCI/DriverKit lifecycle can clear memory decoding and bus mastering.
"$APP" writeconfig16 0x4 0x6 >/dev/null
"$APP" probe
