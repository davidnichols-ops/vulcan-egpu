#!/bin/bash
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEXT_BUNDLE_ID="${DEXT_BUNDLE_ID:-${VULCAN_DEXT_BUNDLE_ID:-com.davidnicholsops.vulcan.amdrx580}}"
APP="$ROOT/dist/VulcanAMDBridge.app"
DEXT="$APP/Contents/Library/SystemExtensions/$DEXT_BUNDLE_ID.dext"
failures=0

pass() { printf 'PASS  %s\n' "$1"; }
fail() { printf 'FAIL  %s\n' "$1"; failures=$((failures + 1)); }
warn() { printf 'WARN  %s\n' "$1"; }

printf '=== VULCAN SIP-off local-development preflight ===\n'

if csrutil status 2>/dev/null | grep -q 'disabled'; then
    pass 'System Integrity Protection is disabled'
else
    fail 'System Integrity Protection is still enabled'
fi

if nvram boot-args 2>/dev/null | grep -q 'amfi_get_out_of_my_way=1'; then
    pass 'AMFI development boot argument is present'
else
    fail 'boot-args lacks amfi_get_out_of_my_way=1 (run: sudo nvram boot-args="amfi_get_out_of_my_way=1" and reboot — see docs/SETUP.md)'
fi

if ioreg -r -c IOPCIDevice -w0 2>/dev/null | grep -q 'df670000'; then
    pass 'AMD PCI device 1002:67df is enumerated'
else
    fail 'AMD PCI device 1002:67df is not currently enumerated'
fi

if [[ -d "$APP" ]]; then
    pass "host app exists: $APP"
else
    fail "host app missing: $APP"
fi

if [[ -d "$DEXT" ]]; then
    pass "embedded DEXT exists: $DEXT"
else
    fail "embedded DEXT missing: $DEXT"
fi

if [[ -d "$APP" ]] && codesign --verify --deep --strict "$APP" >/dev/null 2>&1; then
    pass 'ad-hoc app signature verifies structurally'
else
    fail 'ad-hoc app signature does not verify'
fi

if [[ -d "$DEXT" ]] && codesign -d --entitlements :- "$DEXT" 2>/dev/null | grep -q 'com.apple.developer.driverkit.transport.pci'; then
    pass 'DEXT carries the PCI transport entitlement'
else
    fail 'DEXT lacks the PCI transport entitlement in its embedded signature'
fi

if [[ -d "$APP" ]] && codesign -d --entitlements :- "$APP" 2>/dev/null | grep -q 'com.apple.developer.system-extension.install'; then
    pass 'host carries the system-extension install entitlement'
else
    fail 'host lacks the system-extension install entitlement in its embedded signature'
fi

sysex_developer_output="$(systemextensionsctl developer 2>&1)"
if printf '%s\n' "$sysex_developer_output" | grep -qi 'cannot be used'; then
    warn 'system extension developer mode cannot be inspected while SIP is enabled'
elif printf '%s\n' "$sysex_developer_output" | grep -Eqi 'developer mode.*(on|enabled)'; then
    pass 'system extension developer mode appears enabled'
else
    warn 'system extension developer mode is not confirmed; activate-local-dev.sh will enable it after SIP is disabled'
fi

printf '\n'
if [[ $failures -eq 0 ]]; then
    echo 'Preflight passed.'
    exit 0
fi

printf 'Preflight failed with %d blocking issue(s).\n' "$failures"
exit 1
