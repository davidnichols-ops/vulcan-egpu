#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${VULCAN_HOST:-/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge}"
OUT_DIR="$ROOT/../evidence/control"
mkdir -p "$OUT_DIR"

fail() {
    echo "pcie baseline failed: $*" >&2
    exit 1
}

caps_before="$($HOST configcaps)"
echo "$caps_before"
command_hex="$(printf '%s\n' "$caps_before" | python3 -c 'import sys,re; m=re.search(r"command=0x([0-9a-fA-F]+)",sys.stdin.read()); print(m.group(1) if m else "")')"
[[ -n "$command_hex" ]] || fail 'could not parse PCI command'
command_value=$((16#$command_hex))

printf '%s\n' "$caps_before" | grep -q 'memory=1' || fail 'PCI memory decoding is not enabled'
printf '%s\n' "$caps_before" | grep -q 'power-state=D0' || fail 'device is not in D0'
printf '%s\n' "$caps_before" | grep -q 'speed=8GT/s' || fail 'link is not at expected Gen3 8GT/s speed'
printf '%s\n' "$caps_before" | grep -q 'width=x4' || fail 'link is not at expected x4 width'
printf '%s\n' "$caps_before" | grep -q 'max-speed-encoding=3' || fail 'device does not report Gen3 max speed'
printf '%s\n' "$caps_before" | grep -q 'max-width=x16' || fail 'device does not report x16 max width'

if (( command_value & 0x4 )); then
    echo 'bus-master already enabled'
else
    enable_value="$(printf '0x%04x' $((command_value | 0x4)))"
    echo "enabling PCI bus-master: writeconfig16 0x04 $enable_value"
    write_out="$($HOST writeconfig16 0x04 "$enable_value")"
    echo "$write_out"
    printf '%s\n' "$write_out" | grep -q "readback=$enable_value" || fail 'bus-master enable readback mismatch'
fi

caps_after="$($HOST configcaps)"
echo '--- after bus-master decision ---'
echo "$caps_after"
printf '%s\n' "$caps_after" | grep -q 'busmaster=1' || fail 'bus-master is not enabled after write'
printf '%s\n' "$caps_after" | grep -q 'power-state=D0' || fail 'device left D0 after bus-master enable'
printf '%s\n' "$caps_after" | grep -q 'speed=8GT/s' || fail 'link speed changed after bus-master enable'
printf '%s\n' "$caps_after" | grep -q 'width=x4' || fail 'link width changed after bus-master enable'

snapshot_path="$OUT_DIR/pcie-baseline-busmaster-enabled.json"
"$HOST" snapshot "$snapshot_path" >/dev/null
[[ -s "$snapshot_path" ]] || fail 'snapshot was not written'
echo "snapshot: $snapshot_path"
echo 'PCIE_BASELINE_BUSMASTER_PASS'
