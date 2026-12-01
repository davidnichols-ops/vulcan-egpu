#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILT_APP="$ROOT/dist/VulcanAMDBridge.app"
INSTALLED_APP="/Applications/VulcanAMDBridge.app"
EXE="$INSTALLED_APP/Contents/MacOS/VulcanAMDBridge"
EVIDENCE_DIR="$ROOT/evidence/local-dev"
mkdir -p "$EVIDENCE_DIR"

cd "$ROOT"

echo '=== Building fresh ad-hoc local-development package ==='
./scripts/build-signed-app.sh

if ! csrutil status 2>/dev/null | grep -q 'disabled'; then
    cat >&2 <<'EOF'

SIP is still enabled. This ad-hoc local-development DEXT cannot activate yet.

Apple Silicon Recovery steps (one reboot if you set both now):
  1. Shut down the Mac completely.
  2. Press and hold the power button until "Loading startup options" appears.
  3. Choose Options -> Continue and authenticate as an administrator.
  4. Open Utilities -> Terminal.
  5. Run both:
       csrutil disable
       nvram boot-args="amfi_get_out_of_my_way=1"
  6. Restart normally.
  7. Re-run this script.

Note: Disabling SIP puts this macOS volume into Permissive Security, which blocks
FairPlay-encrypted Mac App Store / iOS apps (normal .dmg / Homebrew apps still work).
See docs/SETUP.md for workarounds (dual APFS volume, .dmg/Homebrew, or paid signing)
and exact steps to revert everything cleanly.
EOF
    exit 1
fi

if ! nvram boot-args 2>/dev/null | grep -q 'amfi_get_out_of_my_way=1'; then
    cat >&2 <<'EOF'

SIP is disabled, but NVRAM boot-args does not contain amfi_get_out_of_my_way=1.
Ad-hoc DriverKit extensions with restricted PCI entitlements require AMFI dev mode.

Run this in Terminal (preserving any existing boot-args you may have), then reboot:
  CURRENT="$(nvram boot-args 2>/dev/null | cut -f2- || true)"
  sudo nvram boot-args="${CURRENT:+$CURRENT }amfi_get_out_of_my_way=1"

Then reboot and re-run this script.
EOF
    exit 1
fi

echo '=== Running preflight ==='
./scripts/preflight-local-dev.sh

echo "=== Installing $INSTALLED_APP ==="
if ! (rm -rf "$INSTALLED_APP" 2>/dev/null && cp -R "$BUILT_APP" "$INSTALLED_APP" 2>/dev/null); then
    sudo rm -rf "$INSTALLED_APP"
    sudo cp -R "$BUILT_APP" "$INSTALLED_APP"
fi

echo '=== Enabling system-extension developer mode ==='
if ! systemextensionsctl developer on 2>"$EVIDENCE_DIR/developer-mode.err"; then
    sudo systemextensionsctl developer on 2>&1 | tee "$EVIDENCE_DIR/developer-mode.log"
else
    echo 'developer mode enabled'
fi

if [[ ! -x "$EXE" ]]; then
    echo "Missing executable: $EXE" >&2
    exit 1
fi

echo '=== Submitting activation request ==='
set +e
"$EXE" activate 2>&1 | tee "$EVIDENCE_DIR/activate.log"
activate_rc=${PIPESTATUS[0]}
set -e

systemextensionsctl list 2>&1 | tee "$EVIDENCE_DIR/systemextensionsctl-list.log" >/dev/null

echo '=== Checking registry status ==='
set +e
"$EXE" status 2>&1 | tee "$EVIDENCE_DIR/status.log"
status_rc=${PIPESTATUS[0]}
set -e

if [[ $status_rc -eq 0 ]]; then
    echo '=== Probing PCI config, BARs, and Polaris registers ==='
    set +e
    "$EXE" probe 2>&1 | tee "$EVIDENCE_DIR/probe.log"
    probe_rc=${PIPESTATUS[0]}
    set -e
else
    probe_rc=1
fi

log show --last 10m --style compact --predicate 'eventMessage CONTAINS "AMDRX580"' 2>/dev/null \
    | tail -120 > "$EVIDENCE_DIR/dext-log-excerpt.log" || true

cat <<EOF

=== Activation summary ===
activation exit: $activate_rc
status exit:     $status_rc
probe exit:      ${probe_rc:-1}
evidence:        $EVIDENCE_DIR

If activation requested user approval:
  System Settings -> Privacy & Security -> allow the VulcanAMDBridge system extension
then re-run:
  $ROOT/scripts/activate-local-dev.sh

Useful direct checks:
  systemextensionsctl list | grep -i vulcan
  $EXE status
  $EXE probe
EOF

[[ $status_rc -eq 0 ]]
