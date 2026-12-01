#!/bin/bash
set -euo pipefail

# Build AMDRX580 as a DriverKit extension using the currently selected Xcode.
# Defaults to local ad-hoc signing so compilation can be validated before Apple
# credentials/provisioning profiles exist. Proper activation requires a real
# signing identity and a DriverKit provisioning profile.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEXT_BUNDLE_ID="${DEXT_BUNDLE_ID:-com.davidnicholsops.vulcan.amdrx580}"
ARCH="${ARCH:-arm64e}"
SIGN_IDENTITY="${SIGN_IDENTITY:--}"
PROFILE="${PROFILE:-}"

if ! SDK="$(xcrun --sdk driverkit --show-sdk-path 2>/dev/null)"; then
    cat >&2 <<'EOF'
ERROR: Apple DriverKit SDK not found.

Command Line Tools alone do not include DriverKit.sdk or `iig`.
You need the full Xcode.app installed and selected:
  1. Install Xcode from the Mac App Store or developer.apple.com (~10+ GB).
  2. Run: sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
  3. Re-run this script.
EOF
    exit 1
fi
IIG="$(xcrun --sdk driverkit -f iig)"
CLANG="$(xcrun --sdk driverkit -f clang++)"
DRIVERKIT_LIBS="$SDK/System/DriverKit/System/Library/Frameworks"
DRIVERKIT_FW="$DRIVERKIT_LIBS/DriverKit.framework/Headers"
PCIDRIVERKIT_FW="$DRIVERKIT_LIBS/PCIDriverKit.framework/Headers"
RESOURCE_DIR="$("$CLANG" -print-resource-dir)"
DRIVERKIT_RT="$RESOURCE_DIR/lib/darwin/libclang_rt.driverkit.a"

DEXT_DIR="$SCRIPT_DIR/$DEXT_BUNDLE_ID.dext"
DEXT_BIN="$DEXT_DIR/$DEXT_BUNDLE_ID"
SOURCE="$SCRIPT_DIR/AMDRX580Driver.cpp"
ENTITLEMENTS="$SCRIPT_DIR/AMDRX580.entitlements.plist"
BUILD_DIR="$SCRIPT_DIR/build"
DRIVERKIT_DEPLOYMENT_TARGET="${DRIVERKIT_DEPLOYMENT_TARGET:-21.0}"
if [[ -z "${DEXT_BUILD_VERSION:-}" ]]; then
    VERSION_COUNTER_FILE="$SCRIPT_DIR/.build-version-counter"
    VERSION_COUNTER="$(cat "$VERSION_COUNTER_FILE" 2>/dev/null || echo 2)"
    VERSION_COUNTER=$((VERSION_COUNTER + 1))
    printf '%s\n' "$VERSION_COUNTER" > "$VERSION_COUNTER_FILE"
    DEXT_BUILD_VERSION="1.$((VERSION_COUNTER / 100)).$((VERSION_COUNTER % 100))"
fi
TARGET="$ARCH-apple-driverkit$DRIVERKIT_DEPLOYMENT_TARGET"

mkdir -p "$BUILD_DIR" "$DEXT_DIR"
rm -rf "$DEXT_DIR/Contents" "$DEXT_DIR/_CodeSignature"

printf '=== Building %s (%s) ===\n' "$DEXT_BUNDLE_ID" "$TARGET"
printf 'SDK: %s\n' "$SDK"

run_iig() {
    local def="$1"
    local name="$2"
    "$IIG" \
        --def "$def" \
        --header "$BUILD_DIR/$name.h" \
        --impl "$BUILD_DIR/$name.iig.cpp" \
        -- \
        -x c++ \
        -D__IIG=1 \
        -isysroot "$SDK" \
        -I "$DRIVERKIT_FW" \
        -I "$PCIDRIVERKIT_FW" \
        -F "$DRIVERKIT_LIBS"
}

compile_obj() {
    local src="$1"
    local out="$2"
    "$CLANG" -target "$TARGET" \
        -isysroot "$SDK" \
        -I "$BUILD_DIR" \
        -I "$DRIVERKIT_FW" \
        -I "$PCIDRIVERKIT_FW" \
        -F "$DRIVERKIT_LIBS" \
        -std=c++17 \
        -Wall \
        -Wno-nullability-completeness \
        -Wno-unused-variable \
        -c "$src" -o "$out"
}

echo 'Running iig...'
run_iig "$SCRIPT_DIR/AMDRX580Driver.iig" AMDRX580Driver
run_iig "$SCRIPT_DIR/AMDRX580UserClient.iig" AMDRX580UserClient

echo 'Compiling...'
compile_obj "$SOURCE" "$BUILD_DIR/AMDRX580Driver.o"
compile_obj "$BUILD_DIR/AMDRX580Driver.iig.cpp" "$BUILD_DIR/AMDRX580Driver.iig.o"
compile_obj "$BUILD_DIR/AMDRX580UserClient.iig.cpp" "$BUILD_DIR/AMDRX580UserClient.iig.o"

echo 'Linking...'
"$CLANG" -target "$TARGET" \
    -isysroot "$SDK" \
    -F "$DRIVERKIT_LIBS" \
    -framework DriverKit \
    -framework PCIDriverKit \
    -nodefaultlibs \
    "$DRIVERKIT_RT" \
    -lc++ \
    "$BUILD_DIR/AMDRX580Driver.o" \
    "$BUILD_DIR/AMDRX580Driver.iig.o" \
    "$BUILD_DIR/AMDRX580UserClient.iig.o" \
    -o "$DEXT_BIN"

echo 'Writing Info.plist...'
cat > "$DEXT_DIR/Info.plist" <<EOF_INFO
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "https://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>$DEXT_BUNDLE_ID</string>
    <key>CFBundleIdentifier</key>
    <string>$DEXT_BUNDLE_ID</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>$DEXT_BUNDLE_ID</string>
    <key>CFBundlePackageType</key>
    <string>DEXT</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>CFBundleSupportedPlatforms</key>
    <array>
        <string>DriverKit</string>
    </array>
    <key>CFBundleVersion</key>
    <string>$DEXT_BUILD_VERSION</string>
    <key>DTPlatformName</key>
    <string>driverkit</string>
    <key>IOKitPersonalities</key>
    <dict>
        <key>AMDRX580</key>
        <dict>
            <key>CFBundleIdentifier</key>
            <string>$DEXT_BUNDLE_ID</string>
            <key>CFBundleIdentifierKernel</key>
            <string>com.apple.kpi.iokit</string>
            <key>IOClass</key>
            <string>IOUserService</string>
            <key>IOPCIMatch</key>
            <string>0x67df1002</string>
            <key>IOPCITunnelCompatible</key>
            <true/>
            <key>IOProviderClass</key>
            <string>IOPCIDevice</string>
            <key>IOUserClass</key>
            <string>AMDRX580Driver</string>
            <key>UserClientProperties</key>
            <dict>
                <key>IOClass</key>
                <string>IOUserUserClient</string>
                <key>IOProviderClass</key>
                <string>AMDRX580Driver</string>
                <key>IOUserClass</key>
                <string>AMDRX580UserClient</string>
            </dict>
            <key>IOUserServerName</key>
            <string>$DEXT_BUNDLE_ID</string>
        </dict>
    </dict>
    <key>OSBundleUsageBehavior</key>
    <string>Interactive</string>
    <key>OSBundleUsageDescription</key>
    <string>VULCAN needs to inspect and control the attached AMD GPU.</string>
    <key>OSMinimumDriverKitVersion</key>
    <string>21.0</string>
</dict>
</plist>
EOF_INFO

if [[ -n "$PROFILE" ]]; then
    [[ -f "$PROFILE" ]] || { echo "DEXT provisioning profile not found: $PROFILE" >&2; exit 1; }
    cp "$PROFILE" "$DEXT_DIR/embedded.provisionprofile"
fi

echo "Signing with identity: $SIGN_IDENTITY"
codesign -s "$SIGN_IDENTITY" \
    --force \
    --entitlements "$ENTITLEMENTS" \
    --options library,runtime \
    "$DEXT_DIR"

printf '\n=== DEXT built ===\n'
printf '  Bundle: %s\n' "$DEXT_DIR"
file "$DEXT_BIN"
codesign -dvvv "$DEXT_DIR" 2>&1 | grep -E 'Identifier|TeamIdentifier|flags|Authority|CDHash' || true
