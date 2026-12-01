#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST="$ROOT/firmware/manifest.json"
[[ -s "$MANIFEST" ]] || { echo 'missing firmware manifest' >&2; exit 1; }
[[ -s "$ROOT/firmware/LICENSE.amdgpu" ]] || { echo 'missing AMD firmware license' >&2; exit 1; }

python3 - "$ROOT" <<'PY'
import json, sys, pathlib
root=pathlib.Path(sys.argv[1])
m=json.load(open(root/'firmware/manifest.json'))
entries=m.get('firmware',[])
assert len(entries)==16, f'expected 16 firmware entries, got {len(entries)}'
required={
 'amdgpu/polaris10_mc.bin','amdgpu/polaris10_smc.bin','amdgpu/polaris10_smc_sk.bin',
 'amdgpu/polaris10_ce_2.bin','amdgpu/polaris10_pfp_2.bin','amdgpu/polaris10_me_2.bin',
 'amdgpu/polaris10_mec_2.bin','amdgpu/polaris10_mec2_2.bin','amdgpu/polaris10_rlc.bin'
}
files={x['file'] for x in entries}
missing=required-files
assert not missing, f'missing required inventory entries: {sorted(missing)}'
for x in entries:
 p=root/'firmware'/x['file']
 assert p.is_file() and p.stat().st_size==x['size'] and p.stat().st_size>0, f'bad file {p}'
print('manifest structure and file sizes OK')
PY

python3 - "$ROOT" <<'PY' >/tmp/vulcan-firmware-sha256-check.txt
import json, sys, pathlib
root=pathlib.Path(sys.argv[1])
m=json.load(open(root/'firmware/manifest.json'))
for x in m['firmware']:
 print(f"{x['sha256']}  {root/'firmware'/x['file']}")
PY
shasum -a 256 -c /tmp/vulcan-firmware-sha256-check.txt | grep -v ': OK$' && {
    echo 'firmware hash mismatch' >&2
    exit 1
}
echo 'firmware hashes OK'
echo 'FIRMWARE_INVENTORY_PASS'
