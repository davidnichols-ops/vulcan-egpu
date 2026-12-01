#!/bin/bash
set -euo pipefail
APP=/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge
for size in 4096 65536 1048576; do
    out="$($APP dmatest "$size" 2>&1)" || { printf '%s\n' "$out"; echo "DMA_ALLOCATION_FAIL size=$size"; exit 1; }
    printf '%s\n' "$out"
    grep -q 'DMA_TEST_PASS' <<<"$out" || { echo "DMA_ALLOCATION_FAIL missing pass size=$size"; exit 1; }
    grep -q 'segments=[1-9]' <<<"$out" || { echo "DMA_ALLOCATION_FAIL no segments size=$size"; exit 1; }
    grep -q 'cpu write/read magic first=0x56534c43 last=0x444d4121' <<<"$out" || { echo "DMA_ALLOCATION_FAIL cpu magic size=$size"; exit 1; }
done
echo DMA_ALLOCATION_PASS
