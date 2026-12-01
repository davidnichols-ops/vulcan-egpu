#!/usr/bin/env python3
"""
pci-dump.py — Dump PCI config for the RX 580 from ioreg (no driver needed)

Reads PCI device properties from IORegistry using `ioreg`.
No kernel extension, no DriverKit, no BAR mapping. Pure observation.

Usage:
  python3 tools/pci-dump.py           # human-readable
  python3 tools/pci-dump.py --json    # JSON output
"""

import subprocess
import json
import sys
import argparse
import re
import struct

TARGET_DEVICE_ID = "67df"
TARGET_VENDOR_ID = "1002"

def run_ioreg():
    """Run ioreg and return output as string."""
    result = subprocess.run(
        ['ioreg', '-p', 'IOService', '-w', '0', '-l'],
        capture_output=True, timeout=30
    )
    # ioreg outputs binary data in some properties; use strings to clean it
    return result.stdout.decode('utf-8', errors='replace')

def parse_ioreg_for_device(text, device_id):
    """Find the PCI device with matching device-id in ioreg output."""
    lines = text.split('\n')
    device_block = []
    in_device = False
    device_depth = -1

    for i, line in enumerate(lines):
        # Look for the compatible property containing our target (e.g. "pci1002,67df")
        if f'pci{TARGET_VENDOR_ID},{device_id}' in line.lower() and 'compatible' in line.lower():
            # Found the device — now collect the surrounding block
            # Walk backwards to find the class IOPCIDevice line
            for j in range(i, max(i-60, -1), -1):
                if 'IOPCIDevice' in lines[j]:
                    device_depth = lines[j].count('|')
                    in_device = True
                    break
            if in_device:
                # Collect from the IOPCIDevice line forward
                start = j
                for k in range(start, min(start + 80, len(lines))):
                    # Stop when we hit a sibling at the same or lower depth
                    if k > start and lines[k].count('|') <= device_depth and 'class IOPCIDevice' in lines[k]:
                        break
                    device_block.append(lines[k])
                break

    return device_block

def parse_properties(block):
    """Parse key-value properties from ioreg block."""
    props = {}
    for line in block:
        # Match "key" = value patterns
        m = re.search(r'"([^"]+)"\s*=\s*(.+)', line.strip())
        if m:
            key = m.group(1)
            val = m.group(2).strip().rstrip(',')
            props[key] = val
    return props

def parse_hex_data(hex_str):
    """Parse ioreg hex data like <df670000> into bytes."""
    clean = hex_str.strip().strip('<>').strip()
    try:
        return bytes.fromhex(clean.replace(' ', ''))
    except ValueError:
        return None

def decode_assigned_addresses(hex_str):
    """Decode PCI assigned-addresses property."""
    data = parse_hex_data(hex_str)
    if not data or len(data) % 20 != 0:
        return []

    entries = []
    for i in range(0, len(data), 20):
        entry = data[i:i+20]
        w0 = struct.unpack_from('<I', entry, 0)[0]
        addr_lo = struct.unpack_from('<I', entry, 4)[0]
        addr_hi = struct.unpack_from('<I', entry, 8)[0]
        size_lo = struct.unpack_from('<I', entry, 12)[0]
        size_hi = struct.unpack_from('<I', entry, 16)[0]

        addr = (addr_hi << 32) | addr_lo
        size = (size_hi << 32) | size_lo
        bar_reg = (w0 >> 24) & 0xFF

        # Determine BAR type
        if addr & 1:
            bar_type = 'I/O'
            addr &= ~0x3
        elif addr & 4:
            bar_type = 'Mem64'
            addr &= ~0xF
        else:
            bar_type = 'Mem32'
            addr &= ~0xF

        entries.append({
            'config_offset': f'0x{bar_reg:02X}',
            'type': bar_type,
            'address': f'0x{addr:012X}',
            'size': size,
            'size_human': f'{size/(1024*1024):.2f} MB' if size >= 1024*1024 else f'{size/1024:.1f} KB',
        })

    return entries

def decode_io_device_memory(prop_str):
    """Decode IODeviceMemory from ioreg string."""
    # Format: (({"address"=61203283968,"length"=268435456}),(...)
    ranges = []
    for m in re.finditer(r'"address"=(\d+),"length"=(\d+)', prop_str):
        addr = int(m.group(1))
        length = int(m.group(2))
        ranges.append({
            'address': f'0x{addr:012X}',
            'length': length,
            'size_human': f'{length/(1024*1024):.2f} MB' if length >= 1024*1024 else f'{length/1024:.1f} KB',
        })
    return ranges

def main():
    parser = argparse.ArgumentParser(description="Dump PCI config for RX 580 from ioreg")
    parser.add_argument('--json', action='store_true', help='Output as JSON')
    args = parser.parse_args()

    print("Reading ioreg...", file=sys.stderr)
    text = run_ioreg()

    block = parse_ioreg_for_device(text, TARGET_DEVICE_ID)
    if not block:
        print(f"ERROR: Could not find PCI device with device-id {TARGET_DEVICE_ID}", file=sys.stderr)
        sys.exit(1)

    props = parse_properties(block)

    # Build the output structure
    result = {
        'device': {
            'vendor_id': '',
            'device_id': '',
            'class_code': '',
            'revision_id': '',
            'subsystem_vendor_id': '',
            'subsystem_id': '',
            'compatible': '',
        },
        'thunderbolt': {
            'tunnelled': '',
        },
        'bars': [],
        'io_device_memory': [],
        'pci_express': {},
        'power_management': {},
        'dext': {},
        'capabilities': {},
    }

    # Parse key properties
    for key, val in props.items():
        if key == 'vendor-id':
            data = parse_hex_data(val)
            if data and len(data) >= 4:
                result['device']['vendor_id'] = f'0x{struct.unpack_from("<I", data, 0)[0]:08X}'
        elif key == 'device-id':
            data = parse_hex_data(val)
            if data and len(data) >= 4:
                result['device']['device_id'] = f'0x{struct.unpack_from("<I", data, 0)[0]:08X}'
        elif key == 'class-code':
            data = parse_hex_data(val)
            if data and len(data) >= 4:
                result['device']['class_code'] = f'0x{struct.unpack_from("<I", data, 0)[0]:08X}'
        elif key == 'revision-id':
            data = parse_hex_data(val)
            if data and len(data) >= 4:
                result['device']['revision_id'] = f'0x{struct.unpack_from("<I", data, 0)[0]:08X}'
        elif key == 'subsystem-vendor-id':
            data = parse_hex_data(val)
            if data and len(data) >= 4:
                result['device']['subsystem_vendor_id'] = f'0x{struct.unpack_from("<I", data, 0)[0]:08X}'
        elif key == 'subsystem-id':
            data = parse_hex_data(val)
            if data and len(data) >= 4:
                result['device']['subsystem_id'] = f'0x{struct.unpack_from("<I", data, 0)[0]:08X}'
        elif key == 'compatible':
            result['device']['compatible'] = val
        elif key == 'IOPCITunnelled':
            result['thunderbolt']['tunnelled'] = val
        elif key == 'assigned-addresses':
            result['bars'] = decode_assigned_addresses(val)
        elif key == 'IODeviceMemory':
            result['io_device_memory'] = decode_io_device_memory(val)
        elif key == 'IOServiceDEXTEntitlements':
            result['dext']['entitlements'] = val
        elif key == 'IOPCIResourced':
            result['dext']['resourced'] = val
        elif key == 'IOPCIExpressLinkCapabilities':
            result['pci_express']['link_capabilities'] = val
        elif key == 'IOPCIExpressLinkStatus':
            result['pci_express']['link_status'] = val
        elif key == 'IOPCIExpressCapabilities':
            result['pci_express']['capabilities'] = val
        elif key == 'IOPCIMSIMessageControl':
            result['pci_express']['msi_message_control'] = val
        elif key == 'IOPowerManagement':
            result['power_management']['state'] = val
        elif key == 'Capability Offsets':
            result['capabilities']['offsets'] = val

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("=== RX 580 PCI Config Dump (from ioreg) ===")
        print()
        print("--- Device Identity ---")
        d = result['device']
        print(f"  Vendor ID:          {d['vendor_id']}")
        print(f"  Device ID:          {d['device_id']}")
        print(f"  Class Code:         {d['class_code']}")
        print(f"  Revision ID:        {d['revision_id']}")
        print(f"  Subsystem Vendor:   {d['subsystem_vendor_id']}")
        print(f"  Subsystem ID:       {d['subsystem_id']}")
        print(f"  Compatible:         {d['compatible']}")
        print()
        print("--- Thunderbolt ---")
        print(f"  Tunnelled:          {result['thunderbolt']['tunnelled']}")
        print()
        print("--- BARs (from assigned-addresses) ---")
        for bar in result['bars']:
            print(f"  Config 0x{bar['config_offset']}: {bar['type']:6s} addr={bar['address']} size={bar['size_human']}")
        print()
        print("--- IODeviceMemory (mapped ranges) ---")
        for r in result['io_device_memory']:
            print(f"  addr={r['address']} size={r['size_human']}")
        print()
        print("--- DriverKit / DEXT ---")
        print(f"  IOServiceDEXTEntitlements: {result['dext'].get('entitlements', 'N/A')}")
        print(f"  IOPCIResourced:            {result['dext'].get('resourced', 'N/A')}")
        print()
        print("--- PCIe Link ---")
        print(f"  Capabilities:  {result['pci_express'].get('capabilities', 'N/A')}")
        print(f"  Link Cap:      {result['pci_express'].get('link_capabilities', 'N/A')}")
        print(f"  Link Status:   {result['pci_express'].get('link_status', 'N/A')}")
        print(f"  MSI Control:   {result['pci_express'].get('msi_message_control', 'N/A')}")
        print()
        print("--- Power Management ---")
        print(f"  State: {result['power_management'].get('state', 'N/A')}")
        print()
        print("--- Capability Offsets ---")
        print(f"  {result['capabilities'].get('offsets', 'N/A')}")

if __name__ == '__main__':
    main()
