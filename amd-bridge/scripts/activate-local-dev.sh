#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/dist/VulcanAMDBridge.app"
EXE="$APP/Contents/MacOS/VulcanAMDBridge"
EVIDENCE_DIR="$ROOT/evidence/local-dev"
mkdir -p "$EVIDENCE_DIR"

cd "$ROOT"

echo '=== Building fresh ad-hoc local-development package ==='
./scripts/build-signed-app.sh

if ! csrutil status 2>/dev/null | grep -q 'disabled'; then
    cat >&2 <<'EOF'

SIP is still enabled. This local-development DEXT cannot activate yet.

Apple Silicon recovery steps:
  1. Shut down the Mac completely.
  2. Press and hold the power button until "Loading startup options" appears.
  3. Choose Options -> Continue and authenticate as an administrator.
  4. Open Utilities -> Terminal.
  5. Run: csrutil disable
  6. Restart normally.
  7. Re-run this script.

Re-enable SIP after the experiment with csrutil enable from the same recovery Terminal.
EOF
    exit 1
fi

echo '=== Running preflight ==='
./scripts/preflight-local-dev.sh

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
