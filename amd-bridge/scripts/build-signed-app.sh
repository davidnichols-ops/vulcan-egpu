#!/bin/bash
set -euo pipefail

# Build VulcanAMDBridge.app with the AMDRX580 DEXT embedded in the location
# required by SystemExtensions: Contents/Library/SystemExtensions.
#
# For real SIP-enabled activation, provide all four values:
#   DEXT_SIGN_IDENTITY  e.g. "Developer ID Application: Name (TEAMID)"
#   APP_SIGN_IDENTITY   e.g. "Developer ID Application: Name (TEAMID)"
#   DEXT_PROFILE        path to the DEXT DriverKit provisioning profile
#   APP_PROFILE         path to the host-app provisioning profile
#
# Without those values this still validates compilation and packaging using
# ad-hoc signatures, but macOS will not activate the result with SIP enabled.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$ROOT/build/host-app"
APP_NAME="${APP_NAME:-VulcanAMDBridge}"
APP_OUT="${APP_OUT:-$ROOT/dist/$APP_NAME.app}"
APP_EXEC_REL="Contents/MacOS/$APP_NAME"

DEXT_BUNDLE_ID="${DEXT_BUNDLE_ID:-com.davidnicholsops.vulcan.amdrx580}"
APP_BUNDLE_ID="${APP_BUNDLE_ID:-com.davidnicholsops.vulcan.amdbhost}"
DEXT_SIGN_IDENTITY="${DEXT_SIGN_IDENTITY:-${SIGN_IDENTITY:--}}"
APP_SIGN_IDENTITY="${APP_SIGN_IDENTITY:-${SIGN_IDENTITY:--}}"
DEXT_PROFILE="${DEXT_PROFILE:-}"
APP_PROFILE="${APP_PROFILE:-}"
DEXT_ARCH="${DEXT_ARCH:-arm64e}"

printf '=== Building %s ===\n' "$APP_NAME"
printf '  app bundle id:  %s\n' "$APP_BUNDLE_ID"
printf '  dext bundle id: %s\n' "$DEXT_BUNDLE_ID"

if [[ -z "$DEXT_PROFILE" || -z "$APP_PROFILE" || "$DEXT_SIGN_IDENTITY" == "-" || "$APP_SIGN_IDENTITY" == "-" ]]; then
    echo 'WARNING: building an ad-hoc local-development app; SIP-enabled activation needs identities and both provisioning profiles.'
fi

mkdir -p "$BUILD_DIR" "$ROOT/dist"

if [[ "${SKIP_DEXT_BUILD:-0}" == "1" ]]; then
    echo 'Skipping DEXT build; using existing dext bundle.'
else
    echo 'Building DEXT...'
    (
        cd "$ROOT"
        DEXT_BUNDLE_ID="$DEXT_BUNDLE_ID" \
        ARCH="$DEXT_ARCH" \
        SIGN_IDENTITY="$DEXT_SIGN_IDENTITY" \
        PROFILE="$DEXT_PROFILE" \
            ./dext/build-dext.sh
    )
fi

echo 'Compiling host executable...'
cat > "$BUILD_DIR/BuildConfig.swift" <<EOF_CONFIG
enum BuildConfig {
    static let dextBundleID = "$DEXT_BUNDLE_ID"
    static let appBundleID = "$APP_BUNDLE_ID"
}
EOF_CONFIG

mkdir -p "$BUILD_DIR"
swiftc -O \
    "$ROOT/host/main.swift" \
    "$BUILD_DIR/BuildConfig.swift" \
    -framework SystemExtensions \
    -framework IOKit \
    -o "$BUILD_DIR/$APP_NAME"

echo "Assembling $APP_OUT"
rm -rf "$APP_OUT"
mkdir -p "$APP_OUT/Contents/MacOS" \
         "$APP_OUT/Contents/Library/SystemExtensions" \
         "$APP_OUT/Contents/Resources"

cp "$BUILD_DIR/$APP_NAME" "$APP_OUT/$APP_EXEC_REL"

cat > "$APP_OUT/Contents/Info.plist" <<EOF_INFO
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "https://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>$APP_NAME</string>
    <key>CFBundleIdentifier</key>
    <string>$APP_BUNDLE_ID</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>$APP_NAME</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>11.0</string>
    <key>NSHumanReadableCopyright</key>
    <string>VULCAN experimental DriverKit host</string>
</dict>
</plist>
EOF_INFO

EMBEDDED_DEXT="$APP_OUT/Contents/Library/SystemExtensions/$DEXT_BUNDLE_ID.dext"
cp -R "$ROOT/dext/$DEXT_BUNDLE_ID.dext" "$EMBEDDED_DEXT"

if [[ -n "$APP_PROFILE" ]]; then
    [[ -f "$APP_PROFILE" ]] || { echo "App provisioning profile not found: $APP_PROFILE" >&2; exit 1; }
    cp "$APP_PROFILE" "$APP_OUT/Contents/embedded.provisionprofile"
fi

cat > "$BUILD_DIR/host.entitlements.plist" <<EOF_ENT
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "https://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.developer.system-extension.install</key>
    <true/>
    <key>com.apple.developer.driverkit.userclient-access</key>
    <array>
        <string>$DEXT_BUNDLE_ID</string>
    </array>
</dict>
</plist>
EOF_ENT

echo "Signing host with identity: $APP_SIGN_IDENTITY"
codesign -s "$APP_SIGN_IDENTITY" \
    --force \
    --entitlements "$BUILD_DIR/host.entitlements.plist" \
    "$APP_OUT"

echo 'Verifying signatures...'
codesign --verify --deep --strict --verbose=2 "$APP_OUT"

printf '\n=== Host app built ===\n'
printf '  %s\n' "$APP_OUT"
printf '  executable: %s\n' "$APP_OUT/$APP_EXEC_REL"
printf '  embedded dext: %s\n' "$EMBEDDED_DEXT"

printf '\nNext for SIP-disabled local development:\n'
printf '  %s activate\n' "$APP_OUT/$APP_EXEC_REL"
printf '  %s status\n' "$APP_OUT/$APP_EXEC_REL"
printf '  %s probe\n' "$APP_OUT/$APP_EXEC_REL"
printf '\nFor SIP-enabled activation, embed real provisioning profiles and copy the app to /Applications first.\n'
