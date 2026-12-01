#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${VULCAN_HOST:-/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge}"
SCRATCH_OFFSET=0x1724  # BAR5 byte offset for Polaris mmBIOS_SCRATCH_0 (dword 0x05c9)
OUT_DIR="$ROOT/../evidence/control"
mkdir -p "$OUT_DIR"

fail() {
    echo "control proof failed: $*" >&2
    exit 1
}

read_scratch() {
    "$HOST" readreg "$SCRATCH_OFFSET" | sed -E 's/.*= (0x[0-9a-fA-F]+).*/\1/'
}

orig_scratch="$(read_scratch)"
[[ "$orig_scratch" =~ ^0x[0-9a-fA-F]{8}$ ]] || fail "could not parse scratch baseline: $orig_scratch"
echo "scratch baseline: $orig_scratch"

write_out="$("$HOST" writereg "$SCRATCH_OFFSET" 0x564c434e)"
echo "$write_out"
echo "$write_out" | grep -q 'readback=0x564c434e' || fail 'direct BAR5 write readback mismatch'
[[ "$(read_scratch)" == '0x564c434e' ]] || fail 'independent direct-write readback mismatch'

rmw_out="$("$HOST" rmwreg "$SCRATCH_OFFSET" 0x0000ffff 0x00004242)"
echo "$rmw_out"
echo "$rmw_out" | grep -q 'wrote=0x564c4242 readback=0x564c4242' || fail 'masked BAR5 RMW readback mismatch'
[[ "$(read_scratch)" == '0x564c4242' ]] || fail 'independent RMW readback mismatch'

restore_out="$("$HOST" writereg "$SCRATCH_OFFSET" "$orig_scratch")"
echo "$restore_out"
[[ "$(read_scratch)" == "$orig_scratch" ]] || fail 'scratch restore mismatch'
echo 'scratch restore verified'

orig_cmd="$("$HOST" probe | python3 -c 'import sys,re; m=re.search(r"PCI command/status\s+= 0x([0-9a-fA-F]+)",sys.stdin.read()); print("0x%04x"%(int(m.group(1),16)&0xffff) if m else "")')"
[[ "$orig_cmd" =~ ^0x[0-9a-fA-F]{4}$ ]] || fail 'could not parse PCI command baseline'
echo "pci command baseline: $orig_cmd"
enabled_cmd="$(printf '0x%04x' $(( orig_cmd | 0x0004 )) )"
config_out="$("$HOST" writeconfig16 0x04 "$enabled_cmd")"
echo "$config_out"
echo "$config_out" | grep -q "readback=$enabled_cmd" || fail 'PCI bus-master enable readback mismatch'
status_after_enable="$("$HOST" probe | grep 'PCI command/status')"
echo "$status_after_enable"
restore_config_out="$("$HOST" writeconfig16 0x04 "$orig_cmd")"
echo "$restore_config_out"
echo "$restore_config_out" | grep -q "readback=$orig_cmd" || fail 'PCI command restore readback mismatch'
echo 'pci command restore verified'

snapshot_path="$OUT_DIR/control-proof-post-restore.json"
"$HOST" snapshot "$snapshot_path" >/dev/null
[[ -s "$snapshot_path" ]] || fail 'snapshot was not written'
echo "snapshot: $snapshot_path"
echo 'CONTROL_CHANNEL_PROOF_PASS'
