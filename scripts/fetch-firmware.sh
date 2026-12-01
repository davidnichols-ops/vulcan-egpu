#!/bin/bash
# fetch-firmware.sh — Download and SHA-256 verify official AMD Polaris 10 microcode
# blobs from upstream linux-firmware using amd-bridge/firmware/manifest.json.
#
# Vulcan does not redistribute proprietary AMD firmware binaries in git.
# Run this script once after cloning to fetch and verify all required blobs.
#
# Usage:
#   ./scripts/fetch-firmware.sh          # Download missing blobs & verify all SHA-256 hashes
#   ./scripts/fetch-firmware.sh --check  # Offline verification only (no downloads)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST="$ROOT/amd-bridge/firmware/manifest.json"
FW_ROOT="$ROOT/amd-bridge/firmware"
CHECK_ONLY=0

if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
elif [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,10p' "$0"
  exit 0
fi

if [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: Firmware manifest not found at $MANIFEST" >&2
  exit 1
fi

python3 - "$MANIFEST" "$FW_ROOT" "$CHECK_ONLY" <<'PY'
import hashlib, json, sys, urllib.request
from pathlib import Path

manifest_path = Path(sys.argv[1])
fw_root = Path(sys.argv[2])
check_only = int(sys.argv[3]) == 1

manifest = json.loads(manifest_path.read_text())
upstream = manifest["upstream"]
commit = upstream["commit"]
repo = upstream["repo"].rstrip("/")

items = []
# License file first
items.append({
    "file": upstream["licenseFile"],
    "sha256": upstream["licenseSha256"],
    "source": f"{repo}/-/raw/{commit}/{upstream['licenseUpstreamPath']}",
    "role": "upstream AMD firmware redistribution license",
})
for entry in manifest["firmware"]:
    items.append({
        "file": entry["file"],
        "sha256": entry["sha256"],
        "source": entry["source"],
        "role": entry.get("role", ""),
    })

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

ok = 0
downloaded = 0
failed = 0

for item in items:
    dest = fw_root / item["file"]
    expected = item["sha256"].lower()
    if dest.exists():
        actual = sha256_file(dest)
        if actual == expected:
            ok += 1
            continue
        if check_only:
            print(f"FAIL [hash mismatch] {item['file']} (got {actual[:12]}, expected {expected[:12]})", file=sys.stderr)
            failed += 1
            continue
        print(f"Re-downloading {item['file']} (checksum mismatch)...")
    else:
        if check_only:
            print(f"MISSING {item['file']}", file=sys.stderr)
            failed += 1
            continue
        print(f"Downloading {item['file']}...")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(item["source"], headers={"User-Agent": "vulcan-fetch-firmware/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        print(f"ERROR: SHA-256 mismatch for {item['file']}! got {actual}, expected {expected}", file=sys.stderr)
        failed += 1
        continue
    tmp.write_bytes(data)
    tmp.replace(dest)
    downloaded += 1
    ok += 1

if failed:
    print(f"\nFirmware verification FAILED ({failed} errors, {ok}/{len(items)} verified).", file=sys.stderr)
    sys.exit(1)

mode = "checked" if check_only else f"verified ({downloaded} downloaded, {ok - downloaded} cached)"
print(f"All {ok}/{len(items)} Polaris 10 firmware files + LICENSE.amdgpu {mode} (SHA-256 OK).")
PY
