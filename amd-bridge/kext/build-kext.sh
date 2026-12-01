#!/bin/bash
# build-kext.sh — Build, sign, and (optionally) install the AMDRX580 kext
set -e

KEXT_NAME="AMDRX580.kext"
KEXT_DIR="$(cd "$(dirname "$0")" && pwd)"
SDK=$(xcrun --sdk macosx --show-sdk-path)
KH="$SDK/System/Library/Frameworks/Kernel.framework/Headers"

cd "$KEXT_DIR"

echo "=== Building AMDRX580 kext (arm64e) ==="
echo "SDK: $SDK"

# Compile main kext
xcrun clang++ -arch arm64e -isysroot "$SDK" -I"$KH" \
  -DKERNEL -DAPPLE -fapple-kext -mkernel \
  -std=c++17 -fno-rtti -fno-exceptions \
  -fno-builtin -fno-common -O2 -w \
  -c AMDRX580Kext.cpp -o AMDRX580Kext.o

# Compile ATOM interpreter (as C++ for kext compatibility)
xcrun clang++ -arch arm64e -isysroot "$SDK" -I"$KH" \
  -DKERNEL -DAPPLE -fapple-kext -mkernel \
  -std=c++17 -fno-rtti -fno-exceptions \
  -fno-builtin -fno-common -O2 -w \
  -x c++ -c atom-interpreter.c -o atom-interpreter.o

echo "✅ Compiled"

# Link
xcrun clang++ -arch arm64e -isysroot "$SDK" -nostdlib -fapple-kext \
  -Xlinker -kext -lkmod -lkmodc++ -lcc_kext \
  -o "$KEXT_NAME/Contents/MacOS/AMDRX580" \
  AMDRX580Kext.o atom-interpreter.o

echo "✅ Linked"

# Ad-hoc sign
codesign -s - --force --deep "$KEXT_NAME"

echo "✅ Signed (ad-hoc)"
echo ""
echo "Kext built: $KEXT_DIR/$KEXT_NAME"
echo ""
echo "To install and load:"
echo "  sudo cp -R $KEXT_NAME /Library/Extensions/"
echo "  sudo chown -R root:wheel /Library/Extensions/$KEXT_NAME"
echo "  sudo chmod -R 755 /Library/Extensions/$KEXT_NAME"
echo "  sudo kmutil load -p /Library/Extensions/$KEXT_NAME"
echo "  # Then approve in System Settings → Privacy & Security"
echo "  # Reboot if prompted"
echo ""
echo "To verify after reboot:"
echo "  kmutil showloaded | grep AMDRX580"
echo ""
echo "Then run the user-space tool:"
echo "  cd .. && swift run amd-mmio"
