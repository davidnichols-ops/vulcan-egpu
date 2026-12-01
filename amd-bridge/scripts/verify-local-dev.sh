#!/bin/bash
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEXT_BUNDLE_ID="${VULCAN_DEXT_BUNDLE_ID:-com.davidnicholsops.vulcan.amdrx580}"
if [[ -x "/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge" ]]; then
    APP="/Applications/VulcanAMDBridge.app"
else
    APP="$ROOT/dist/VulcanAMDBridge.app"
fi
EXE="$APP/Contents/MacOS/VulcanAMDBridge"

printf '%s\n' '=== systemextensionsctl entries ==='
systemextensionsctl list 2>&1 | grep -i -E "vulcan|amdrx580|$DEXT_BUNDLE_ID" || echo 'no VULCAN system extension entry found'

printf '\n%s\n' '=== IORegistry entries ==='
ioreg -r -w0 2>/dev/null | grep -i -E "AMDRX580|$DEXT_BUNDLE_ID" | head -30 || echo 'no AMDRX580 registry service found'

printf '\n%s\n' '=== host status ==='
if [[ -x "$EXE" ]]; then
    "$EXE" status
else
    echo "missing executable: $EXE"
fi

printf '\n%s\n' '=== host probe ==='
if [[ -x "$EXE" ]]; then
    "$EXE" probe
fi

printf '\n%s\n' '=== recent AMDRX580 logs ==='
log show --last 15m --style compact --predicate 'eventMessage CONTAINS "AMDRX580"' 2>/dev/null | tail -80 || true
