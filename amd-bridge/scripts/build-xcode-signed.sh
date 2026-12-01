#!/bin/bash
set -euo pipefail

if [ $# -ne 1 ]; then
  echo "usage: $0 TEAM_ID" >&2
  echo "Builds the Xcode target with automatic Apple Development signing." >&2
  echo "Prerequisite: the paid Apple Developer account is added in Xcode Settings -> Accounts." >&2
  exit 2
fi

TEAM_ID="$1"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v xcodegen >/dev/null 2>&1; then
  echo "xcodegen is required; install it or open the existing generated project in Xcode." >&2
  exit 1
fi

xcodegen generate
xcodebuild \
  -project VulcanAMDBridge.xcodeproj \
  -scheme VulcanAMDBridge \
  -configuration Debug \
  -derivedDataPath build/xcode-signed \
  DEVELOPMENT_TEAM="$TEAM_ID" \
  CODE_SIGN_STYLE=Automatic \
  -allowProvisioningUpdates \
  -allowProvisioningDeviceRegistration \
  build

APP="$ROOT/build/xcode-signed/Build/Products/Debug/VulcanAMDBridge.app"
DEXT="$APP/Contents/Library/SystemExtensions/AMDRX580.dext"

[ -d "$APP" ] || { echo "missing app: $APP" >&2; exit 1; }
[ -d "$DEXT" ] || { echo "missing embedded dext: $DEXT" >&2; exit 1; }

printf '\nBuilt signed development app:\n  %s\n\n' "$APP"
printf '%s\n' 'Embedded provisioning profiles:'
find "$APP" -name embedded.provisionprofile -print

printf '\n%s\n' 'Signature summary:'
codesign -dv --verbose=2 "$APP" 2>&1 | grep -E '^(Identifier|TeamIdentifier|Authority)=' || true
printf '\n%s\n' 'DEXT signature summary:'
codesign -dv --verbose=2 "$DEXT" 2>&1 | grep -E '^(Identifier|TeamIdentifier|Authority)=' || true

cat <<NEXT

Next:
  sudo rm -rf /Applications/VulcanAMDBridge.app
  sudo cp -R "$APP" /Applications/VulcanAMDBridge.app
  /Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge activate

Then approve the system extension in System Settings if prompted and run:
  systemextensionsctl list
  /Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge status
  /Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge probe
NEXT
