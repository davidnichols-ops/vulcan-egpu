#!/bin/bash
set -euo pipefail
APP=/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUTDIR="${1:-$ROOT/evidence/reset}"
mkdir -p "$OUTDIR"
echo '--- pre-reset snapshot ---'
"$APP" snapshot "$OUTDIR/pre-reset-snapshot.json"
pre_cfg="$($APP readconfig32 0x04)"
printf '%s\n' "$pre_cfg"
if [[ "$pre_cfg" != *0x00100006* ]]; then
    echo "RESET_PROOF_FAIL baseline command/status is not memory+busmaster enabled"
    exit 1
fi
pre_grbm="$($APP readreg 0x8010)"
printf '%s\n' "$pre_grbm"
if [[ "$pre_grbm" == *0xffffffff* ]]; then
    echo "RESET_PROOF_FAIL baseline BAR5 reads all ones"
    exit 1
fi
echo '--- install reset canary in CP_RB0_WPTR ---'
"$APP" writereg 0xc114 0x00000001 | tee "$OUTDIR/reset-canary-write.txt"
grep -q 'readback=0x00000001' "$OUTDIR/reset-canary-write.txt"
echo '--- controlled vendor reset ---'
"$APP" resetproof | tee "$OUTDIR/resetproof-output.txt"
grep -q RESET_PROOF_PASS "$OUTDIR/resetproof-output.txt"
sleep 0.2
canary="$($APP readreg 0xc114)"
printf '%s\n' "$canary" | tee "$OUTDIR/reset-canary-after.txt"
if [[ "$canary" == *0x00000001* ]]; then
    echo 'RESET_PROOF_FAIL canary unchanged; reset write likely did not affect GRBM state'
    "$APP" writereg 0xc114 0x00000000 || true
    exit 1
fi
if [[ "$canary" != *0x00000000* ]]; then
    echo 'RESET_PROOF_FAIL CP canary changed to an unexpected nonzero state'
    "$APP" writereg 0xc114 0x00000000 || true
    exit 1
fi
echo '--- post-reset snapshot ---'
"$APP" snapshot "$OUTDIR/post-reset-snapshot.json"
post_grbm="$($APP readreg 0x8010)"
printf '%s\n' "$post_grbm"
if [[ "$post_grbm" == *0xffffffff* ]]; then
    echo "RESET_PROOF_FAIL post-reset BAR5 reads all ones"
    exit 1
fi
post_cfg="$($APP readconfig32 0x04)"
printf '%s\n' "$post_cfg"
if [[ "$post_cfg" != *0x00100006* ]]; then
    echo "RESET_PROOF_FAIL post-reset command/status lost memory+busmaster"
    exit 1
fi
echo RESET_CONTROL_PASS
