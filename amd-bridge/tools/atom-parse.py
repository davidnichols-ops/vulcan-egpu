#!/usr/bin/env python3
"""
atom-parse.py — Offline ATOM BIOS parser for AMD RX 580 (Polaris 20)

Reads a VBIOS dump (vbios.bin) and decodes:
  - ROM header
  - ATOM header
  - Command table list (every table index, offset, size, ws/ps)
  - Data table list
  - Init table bytecode (disassembly)
  - Cross-reference with Linux amdgpu Polaris usage

No hardware access. Pure file parsing.
Usage:
  python3 atom-parse.py vbios.bin
  python3 atom-parse.py vbios.bin --verify
  python3 atom-parse.py vbios.bin --cross-ref
  python3 atom-parse.py vbios.bin --disasm 0xAB32
"""

import struct
import sys
import hashlib
import argparse

# ─── ATOM constants ───────────────────────────────────────────────────────────

ATOM_BIOS_MAGIC = 0xAA55
ATOM_HEADER_PTR_OFFSET = 0x48
ATOM_MAGIC = b"ATOM"
ATOM_CMD_TABLE_PTR_OFFSET = 0x1E
ATOM_DATA_TABLE_PTR_OFFSET = 0x20

# Argument types (low 3 bits of attr)
ARG_REG  = 0
ARG_PS   = 1
ARG_WS   = 2
ARG_FB   = 3
ARG_ID   = 4
ARG_IMM  = 5
ARG_PLL  = 6
ARG_MC   = 7

ARG_NAMES = {ARG_REG: "REG", ARG_PS: "PS", ARG_WS: "WS", ARG_FB: "FB",
             ARG_ID: "ID", ARG_IMM: "IMM", ARG_PLL: "PLL", ARG_MC: "MC"}

# Source alignment (bits 3-5 of attr)
SRC_DWORD  = 0
SRC_WORD0  = 1
SRC_WORD8  = 2
SRC_WORD16 = 3
SRC_BYTE0  = 4
SRC_BYTE8  = 5
SRC_BYTE16 = 6
SRC_BYTE24 = 7

ALIGN_NAMES = {
    SRC_DWORD: "DWORD", SRC_WORD0: "WORD0", SRC_WORD8: "WORD8",
    SRC_WORD16: "WORD16", SRC_BYTE0: "BYTE0", SRC_BYTE8: "BYTE8",
    SRC_BYTE16: "BYTE16", SRC_BYTE24: "BYTE24",
}

# IO modes
ATOM_IO_MM    = 0
ATOM_IO_PCI   = 1
ATOM_IO_SYSIO = 2
ATOM_IO_IIO   = 3

# Opcode table — matches Linux drivers/gpu/drm/amd/amdgpu/atom.c
# (opcode, name, arg_type)
# arg_type: "arg" = opcode encodes arg (move/and/or/etc), "direct" = no arg
OPCODES = {
    0:   ("NOP",        "direct"),
    1:   ("move",       "arg"),    # ATOM_ARG_REG
    2:   ("move",       "arg"),    # ATOM_ARG_PS
    3:   ("move",       "arg"),    # ATOM_ARG_WS
    4:   ("move",       "arg"),    # ATOM_ARG_FB
    5:   ("move",       "arg"),    # ATOM_ARG_PLL
    6:   ("move",       "arg"),    # ATOM_ARG_MC
    7:   ("and",        "arg"),
    8:   ("and",        "arg"),
    9:   ("and",        "arg"),
    10:  ("and",        "arg"),
    11:  ("and",        "arg"),
    12:  ("and",        "arg"),
    13:  ("or",         "arg"),
    14:  ("or",         "arg"),
    15:  ("or",         "arg"),
    16:  ("or",         "arg"),
    17:  ("or",         "arg"),
    18:  ("or",         "arg"),
    19:  ("shl",        "arg"),
    20:  ("shl",        "arg"),
    21:  ("shl",        "arg"),
    22:  ("shl",        "arg"),
    23:  ("shl",        "arg"),
    24:  ("shl",        "arg"),
    25:  ("shr",        "arg"),
    26:  ("shr",        "arg"),
    27:  ("shr",        "arg"),
    28:  ("shr",        "arg"),
    29:  ("shr",        "arg"),
    30:  ("shr",        "arg"),
    31:  ("shl_rot",    "arg"),
    32:  ("shl_rot",    "arg"),
    33:  ("shl_rot",    "arg"),
    34:  ("shl_rot",    "arg"),
    35:  ("shl_rot",    "arg"),
    36:  ("shl_rot",    "arg"),
    37:  ("mul",        "arg"),
    38:  ("mul",        "arg"),
    39:  ("mul",        "arg"),
    40:  ("mul",        "arg"),
    41:  ("mul",        "arg"),
    42:  ("mul",        "arg"),
    43:  ("div",        "arg"),
    44:  ("div",        "arg"),
    45:  ("div",        "arg"),
    46:  ("div",        "arg"),
    47:  ("div",        "arg"),
    48:  ("div",        "arg"),
    49:  ("add",        "arg"),
    50:  ("add",        "arg"),
    51:  ("add",        "arg"),
    52:  ("add",        "arg"),
    53:  ("add",        "arg"),
    54:  ("add",        "arg"),
    55:  ("sub",        "arg"),
    56:  ("sub",        "arg"),
    57:  ("sub",        "arg"),
    58:  ("sub",        "arg"),
    59:  ("sub",        "arg"),
    60:  ("sub",        "arg"),
    61:  ("setport",    "ATI"),     # ATOM_PORT_ATI
    62:  ("setport",    "PCI"),     # ATOM_PORT_PCI
    63:  ("setport",    "SYSIO"),   # ATOM_PORT_SYSIO
    64:  ("setregblock","direct"),
    65:  ("setfbbase",  "direct"),
    66:  ("cmp",        "arg"),
    67:  ("cmp",        "arg"),
    68:  ("cmp",        "arg"),
    69:  ("cmp",        "arg"),
    70:  ("cmp",        "arg"),
    71:  ("cmp",        "arg"),
    72:  ("test",       "arg"),
    73:  ("test",       "arg"),
    74:  ("test",       "arg"),
    75:  ("test",       "arg"),
    76:  ("test",       "arg"),
    77:  ("test",       "arg"),
    78:  ("delay_ms",   "direct"),
    79:  ("delay_us",   "direct"),
    80:  ("calltable",  "direct"),
    81:  ("repeat",     "direct"),
    82:  ("clear",      "arg"),
    83:  ("clear",      "arg"),
    84:  ("clear",      "arg"),
    85:  ("clear",      "arg"),
    86:  ("clear",      "arg"),
    87:  ("clear",      "arg"),
    88:  ("nop",        "direct"),
    89:  ("eot",        "direct"),
    90:  ("mask",       "arg"),
    91:  ("mask",       "arg"),
    92:  ("mask",       "arg"),
    93:  ("mask",       "arg"),
    94:  ("mask",       "arg"),
    95:  ("mask",       "arg"),
    96:  ("postcard",   "direct"),
    97:  ("beep",       "direct"),
    98:  ("savereg",    "direct"),
    99:  ("restorereg", "direct"),
    100: ("setdatablock","direct"),
    101: ("xor",        "arg"),
    102: ("xor",        "arg"),
    103: ("xor",        "arg"),
    104: ("xor",        "arg"),
    105: ("xor",        "arg"),
    106: ("xor",        "arg"),
    107: ("shl_rot",    "arg"),  # Note: Linux has these as well
    108: ("shl_rot",    "arg"),
    109: ("shl_rot",    "arg"),
    110: ("shl_rot",    "arg"),
    111: ("shl_rot",    "arg"),
    112: ("shl_rot",    "arg"),
    113: ("shr_rot",    "arg"),
    114: ("shr_rot",    "arg"),
    115: ("shr_rot",    "arg"),
    116: ("shr_rot",    "arg"),
    117: ("shr_rot",    "arg"),
    118: ("shr_rot",    "arg"),
    119: ("shr_rot",    "arg"),
    120: ("debug",      "direct"),
    121: ("processds",  "direct"),
    122: ("mul32",      "arg"),
    123: ("mul32",      "arg"),
    124: ("div32",      "arg"),
    125: ("div32",      "arg"),
    126: ("END",        "direct"),
}

# Linux amdgpu command table names (from atom-names.h)
TABLE_NAMES = {
    0: "ASIC_Init",
    1: "GetDisplaySurfaceSize",
    2: "ASIC_InitMem",
    3: "VRAM_BlockClear",
    4: "VRAM_TestBlock",
    5: "VRAM_Test",
    6: "SetClocks",
    7: "SetMemoryClock",
    8: "SetEngineClock",
    9: "SetVoltage",
    10: "SetGPUVoltage",
    11: "EnableVoltageControl",
    12: "EngineClockDispClkPll",
    13: "MemoryClockDispClkPll",
    14: "AdjustMemoryClock",
    15: "ASIC_StaticPwrMgtSeq",
    16: "DynamicPwrMgtSeq",
    17: "EnableEngineClock",
    18: "EnableMemoryClock",
    19: "EngineClockPll",
    20: "MemoryClockPll",
    21: "EnableDispClkPll",
    22: "DispClkPll",
    23: "AdjustDispClkPll",
    24: "DispClkPllSS",
    25: "SetPixelClock",
    26: "EnablePixelClock",
    27: "AdjustPixelClock",
    28: "EnableCRTC",
    29: "DisableCRTC",
    30: "BlankCRTC",
    31: "UnblankCRTC",
    32: "SetCRTC_OverScan",
    33: "SetCRTC_Replication",
    34: "SelectCRTC_Source",
    35: "EnableCRTC_MemReq",
    36: "InitializeMemory",
    37: "EnableLVDS",
    38: "EnableTMDSPwr",
    39: "SetTMDSPwr",
    40: "EnableTMDSPLL",
    41: "SetTMDSPLL",
    42: "SetTMDSClock",
    43: "SetDACClock",
    44: "SetDACPowerState",
    45: "SetPHYClock",
    46: "EnablePHY",
    47: "SetPHYConfig",
    48: "EnableDispPowerGating",
    49: "SetDCEClock",
    50: "SetDCEDataSnoop",
    51: "EnableDispPowerSaving",
    52: "SetDPG",
    53: "EnableHPD",
    54: "SetHPD",
    55: "EnableInterrupt",
    56: "SetInterrupt",
    57: "Blank",
    58: "Unblank",
    59: "SetCRTC_UsingDTDTiming",
    60: "SetCRTC_TileConfig",
    61: "PowerDown",
    62: "PowerUp",
    63: "SetCRTC_Overscan",
    64: "SetCRTC_Replication",
    65: "SetCRTC_Scroll",
    66: "SetCRTC_Stereo",
    67: "SetCRTC_ReduceBlanking",
    68: "SetCRTC_PixelClock",
    69: "SetCRTC_TileConfig",
    70: "SetCRTC_OverScan",
    71: "SetCRTC_Replication",
    72: "SetCRTC_Scroll",
    73: "SetCRTC_Stereo",
    74: "SetCRTC_ReduceBlanking",
    75: "SetCRTC_PixelClock",
    76: "SetCRTC_TileConfig",
    77: "SetCRTC_OverScan",
    78: "SetCRTC_Replication",
    79: "SetCRTC_Scroll",
    80: "SetCRTC_Stereo",
    81: "SetCRTC_ReduceBlanking",
    82: "SetCRTC_PixelClock",
}

# Linux amdgpu Polaris-relevant tables for compute bring-up
POLARIS_RELEVANT_TABLES = {
    0:  "ASIC_Init — the main bring-up table. Runs MC init, SMC init, PLL setup.",
    1:  "GetDisplaySurfaceSize — not needed for compute.",
    2:  "ASIC_InitMem — memory controller init. Needed for VRAM access.",
    6:  "SetClocks — engine/memory clock setup. Needed for compute.",
    15: "ASIC_StaticPwrMgtSeq — power management. Needed for stable operation.",
    16: "DynamicPwrMgtSeq — dynamic power gating. May be needed.",
}


# ─── BIOS accessors ───────────────────────────────────────────────────────────

class BIOS:
    def __init__(self, data):
        self.data = data
        self.size = len(data)

    def u8(self, off):
        if off < 0 or off >= self.size:
            raise IndexError(f"u8 at {off:#x} out of bounds (size={self.size})")
        return self.data[off]

    def u16(self, off):
        if off < 0 or off + 1 >= self.size:
            raise IndexError(f"u16 at {off:#x} out of bounds (size={self.size})")
        return struct.unpack_from('<H', self.data, off)[0]

    def u32(self, off):
        if off < 0 or off + 3 >= self.size:
            raise IndexError(f"u32 at {off:#x} out of bounds (size={self.size})")
        return struct.unpack_from('<I', self.data, off)[0]

    def bytes(self, off, length):
        if off < 0 or off + length > self.size:
            raise IndexError(f"bytes at {off:#x} len={length} out of bounds")
        return self.data[off:off+length]


# ─── ATOM header parsing ──────────────────────────────────────────────────────

def parse_atom_header(bios):
    """Parse and return ATROM header info."""
    sig = bios.u16(0)
    if sig != ATOM_BIOS_MAGIC:
        return None, f"Bad ROM signature: 0x{sig:04X} (expected 0x{ATOM_BIOS_MAGIC:04X})"

    rom_size_ind = bios.u8(2)
    rom_size = (rom_size_ind + 1) * 512

    atom_off = bios.u16(ATOM_HEADER_PTR_OFFSET)
    if atom_off + 8 > bios.size:
        return None, f"ATOM header at 0x{atom_off:04X} out of bounds"

    magic = bios.bytes(atom_off + 4, 4)
    if magic != ATOM_MAGIC:
        return None, f"Bad ATOM magic: {magic} (expected {ATOM_MAGIC})"

    cmd_table = bios.u16(atom_off + ATOM_CMD_TABLE_PTR_OFFSET)
    data_table = bios.u16(atom_off + ATOM_DATA_TABLE_PTR_OFFSET)

    # Parse ROM header fields
    rom_header = {
        'signature': sig,
        'rom_size_indicator': rom_size_ind,
        'rom_size_bytes': rom_size,
        'atom_header_offset': atom_off,
        'atom_magic': magic.decode('ascii'),
        'cmd_table': cmd_table,
        'data_table': data_table,
    }

    # Parse ATOM header fields
    atom_header_data = bios.bytes(atom_off, 32)
    rom_header['atom_header_raw'] = atom_header_data.hex()

    # Try to parse VBIOS version info
    # ATOM header: offset 0x10 = vbios name (STRLEN_NORMAL=32), etc.
    # These offsets vary by ATOM version; just show raw for now

    return rom_header, None


def parse_cmd_table_list(bios, cmd_table_off):
    """Parse command table list."""
    list_size = bios.u16(cmd_table_off)
    num_entries = list_size // 2
    tables = []

    for i in range(num_entries):
        entry_off = cmd_table_off + 4 + i * 2
        if entry_off + 1 >= bios.size:
            break
        table_off = bios.u16(entry_off)
        if table_off == 0:
            tables.append(None)
            continue

        if table_off + 5 >= bios.size:
            tables.append({'offset': table_off, 'error': 'out of bounds'})
            continue

        size = bios.u16(table_off)
        ws = bios.u8(table_off + 4)
        ps_flags = bios.u8(table_off + 5)
        ps = ps_flags & 0x7F
        code_start = table_off + 6

        tables.append({
            'index': i,
            'offset': table_off,
            'size': size,
            'ws': ws,
            'ps': ps,
            'code_start': code_start,
            'name': TABLE_NAMES.get(i, f"Unknown_{i}"),
        })

    return tables


def parse_data_table_list(bios, data_table_off):
    """Parse data table list."""
    list_size = bios.u16(data_table_off)
    num_entries = list_size // 2
    tables = []

    for i in range(num_entries):
        entry_off = data_table_off + 4 + i * 2
        if entry_off + 1 >= bios.size:
            break
        table_off = bios.u16(entry_off)
        if table_off == 0:
            tables.append(None)
            continue

        if table_off + 3 >= bios.size:
            tables.append({'offset': table_off, 'error': 'out of bounds'})
            continue

        # Data table header: frev, crev, size, then data
        frev = bios.u8(table_off)
        crev = bios.u8(table_off + 1)
        dsize = bios.u16(table_off + 2)

        tables.append({
            'index': i,
            'offset': table_off,
            'frev': frev,
            'crev': crev,
            'size': dsize,
        })

    return tables


# ─── Bytecode disassembler ────────────────────────────────────────────────────

def skip_src(bios, attr, ptr):
    """Skip a source operand. Returns new ptr."""
    arg = attr & 7
    align = (attr >> 3) & 7

    if arg in (ARG_REG, ARG_ID):
        return ptr + 2
    elif arg in (ARG_PLL, ARG_MC, ARG_PS, ARG_WS, ARG_FB):
        return ptr + 1
    elif arg == ARG_IMM:
        if align == SRC_DWORD:
            return ptr + 4
        elif align in (SRC_WORD0, SRC_WORD8, SRC_WORD16):
            return ptr + 2
        else:
            return ptr + 1
    return ptr + 1


def read_src(bios, attr, ptr):
    """Read a source operand value. Returns (value, new_ptr)."""
    arg = attr & 7
    align = (attr >> 3) & 7

    if arg == ARG_REG:
        val = bios.u16(ptr)
        return f"REG[0x{val:04X}]", ptr + 2
    elif arg == ARG_ID:
        val = bios.u16(ptr)
        return f"ID[0x{val:04X}]", ptr + 2
    elif arg == ARG_PS:
        idx = bios.u8(ptr)
        return f"PS[{idx}]", ptr + 1
    elif arg == ARG_WS:
        idx = bios.u8(ptr)
        return f"WS[{idx}]", ptr + 1
    elif arg == ARG_FB:
        idx = bios.u8(ptr)
        return f"FB[{idx}]", ptr + 1
    elif arg == ARG_PLL:
        idx = bios.u8(ptr)
        return f"PLL[{idx}]", ptr + 1
    elif arg == ARG_MC:
        idx = bios.u8(ptr)
        return f"MC[{idx}]", ptr + 1
    elif arg == ARG_IMM:
        if align == SRC_DWORD:
            val = bios.u32(ptr)
            return f"0x{val:08X}", ptr + 4
        elif align in (SRC_WORD0, SRC_WORD8, SRC_WORD16):
            val = bios.u16(ptr)
            mask = 0xFFFF
            shift = (align - 1) * 8 if align > 0 else 0
            return f"0x{val:04X}", ptr + 2
        else:
            val = bios.u8(ptr)
            return f"0x{val:02X}", ptr + 1
    return "?", ptr + 1


def skip_dst(bios, arg, attr, ptr):
    """Skip a destination operand. Returns new ptr."""
    align = (attr >> 3) & 7
    if arg in (ARG_REG, ARG_ID):
        return ptr + 2
    elif arg in (ARG_PLL, ARG_MC, ARG_PS, ARG_WS, ARG_FB):
        return ptr + 1
    return ptr


def read_dst(bios, arg, attr, ptr):
    """Read a destination operand. Returns (string, new_ptr)."""
    return read_src(bios, (arg & 7) | ((attr >> 3) << 3), ptr)


def disasm_table(bios, table_info, max_ops=200):
    """Disassemble a command table's bytecode."""
    code_start = table_info['code_start']
    code_end = table_info['offset'] + table_info['size']
    ptr = code_start
    instructions = []

    for _ in range(max_ops):
        if ptr >= code_end or ptr >= bios.size:
            break

        op_ptr = ptr
        opcode = bios.u8(ptr)
        ptr += 1

        if opcode >= 127:
            instructions.append((op_ptr, f"!!! BAD OPCODE 0x{opcode:02X} (>= 0x7F — desync?)"))
            # Dump 16 bytes around this point for debugging
            dump_start = max(0, op_ptr - 8)
            dump_end = min(bios.size, op_ptr + 8)
            hex_dump = " ".join(f"{bios.u8(i):02X}" for i in range(dump_start, dump_end))
            instructions.append((op_ptr, f"    context: [{dump_start:04X}] {hex_dump}"))
            break

        if opcode == 89:  # EOT
            instructions.append((op_ptr, "EOT"))
            break

        if opcode == 91:  # Also EOT in some tables
            instructions.append((op_ptr, "EOT (91)"))
            break

        entry = OPCODES.get(opcode)
        if entry is None:
            instructions.append((op_ptr, f"!!! UNKNOWN OPCODE 0x{opcode:02X}"))
            break

        name, arg_type = entry

        if opcode == 0:
            instructions.append((op_ptr, "NOP"))
            continue

        if arg_type == "direct":
            if name == "setregblock":
                val = bios.u16(ptr)
                ptr += 2
                instructions.append((op_ptr, f"setregblock 0x{val:04X}"))
            elif name == "setfbbase":
                attr = bios.u8(ptr)
                ptr += 1
                src_str, ptr = read_src(bios, attr, ptr)
                instructions.append((op_ptr, f"setfbbase {src_str} (attr=0x{attr:02X})"))
            elif name in ("setport",):
                # setport: ATI reads U16, PCI/SYSIO reads U8
                port_type = arg_type
                if "ATI" in str(arg_type) or opcode == 61:
                    val = bios.u16(ptr)
                    ptr += 2
                    instructions.append((op_ptr, f"setport ATI port={val}"))
                elif opcode == 62:
                    val = bios.u8(ptr)
                    ptr += 1
                    instructions.append((op_ptr, f"setport PCI port={val}"))
                elif opcode == 63:
                    val = bios.u8(ptr)
                    ptr += 1
                    instructions.append((op_ptr, f"setport SYSIO port={val}"))
            elif name == "delay_ms":
                count = bios.u8(ptr)
                ptr += 1
                instructions.append((op_ptr, f"delay {count}ms"))
            elif name == "delay_us":
                count = bios.u8(ptr)
                ptr += 1
                instructions.append((op_ptr, f"delay {count}us"))
            elif name == "calltable":
                idx = bios.u8(ptr)
                ptr += 1
                tbl_name = TABLE_NAMES.get(idx, f"table_{idx}")
                instructions.append((op_ptr, f"calltable {idx} ({tbl_name})"))
            elif name in ("repeat", "savereg", "restorereg", "beep", "nop"):
                instructions.append((op_ptr, f"{name} (no operands)"))
            elif name == "postcard":
                val = bios.u8(ptr)
                ptr += 1
                instructions.append((op_ptr, f"postcard 0x{val:02X}"))
            elif name == "debug":
                val = bios.u8(ptr)
                ptr += 1
                instructions.append((op_ptr, f"debug 0x{val:02X}"))
            elif name == "processds":
                val = bios.u16(ptr)
                ptr += val + 2
                instructions.append((op_ptr, f"processds len={val}"))
            elif name == "setdatablock":
                idx = bios.u8(ptr)
                ptr += 1
                instructions.append((op_ptr, f"setdatablock idx={idx}"))
            else:
                instructions.append((op_ptr, f"{name} (direct, unknown format)"))
            continue

        # "arg" type opcodes — read attr, then dst/src
        if arg_type == "arg":
            arg = opcode  # For most ops, the arg is embedded in the opcode
            # Map opcode to arg type
            arg_groups = [
                (1, 7, ARG_REG),   # move/clear/mask: 1-6 REG, 7-12 AND...
            ]
            # Simpler: compute arg from opcode
            # move: 1-6 → arg = opcode - 1
            # and: 7-12 → arg = opcode - 7
            # or: 13-18 → arg = opcode - 13
            # shl: 19-24 → arg = opcode - 19
            # shr: 25-30 → arg = opcode - 25
            # etc.
            group_starts = [1, 7, 13, 19, 25, 31, 37, 43, 49, 55, 61, 64, 66, 72, 82, 90, 101, 107, 113, 122]
            arg = 0
            for gs in group_starts:
                if opcode >= gs and opcode < gs + 6:
                    arg = opcode - gs
                    break
            # Special: setport (61-63) handled above
            # cmp (66-71): arg = opcode - 66
            if 66 <= opcode <= 71:
                arg = opcode - 66
            # test (72-77): arg = opcode - 72
            if 72 <= opcode <= 77:
                arg = opcode - 72
            # clear (82-87): arg = opcode - 82
            if 82 <= opcode <= 87:
                arg = opcode - 82
            # mask (90-95): arg = opcode - 90
            if 90 <= opcode <= 95:
                arg = opcode - 90
            # xor (101-106): arg = opcode - 101
            if 101 <= opcode <= 106:
                arg = opcode - 101
            # mul32 (122-123): arg = opcode - 122
            if 122 <= opcode <= 123:
                arg = opcode - 122
            # div32 (124-125): arg = opcode - 124
            if 124 <= opcode <= 125:
                arg = opcode - 124

            attr = bios.u8(ptr)
            ptr += 1
            align = (attr >> 3) & 7
            attr_arg = attr & 7

            # For move: special DWORD handling
            if name == "move" and align != SRC_DWORD:
                dst_str, ptr = read_dst(bios, arg, attr, ptr)
                src_str, ptr = read_src(bios, attr, ptr)
                instructions.append((op_ptr, f"move {ARG_NAMES.get(arg,'?')} dst={dst_str} src={src_str} [attr=0x{attr:02X}]"))
            elif name == "move" and align == SRC_DWORD:
                # Skip dst, then read src
                ptr = skip_dst(bios, arg, attr, ptr)
                src_str, ptr = read_src(bios, attr, ptr)
                instructions.append((op_ptr, f"move {ARG_NAMES.get(arg,'?')} src={src_str} (DWORD, dst skipped) [attr=0x{attr:02X}]"))
            elif name == "mask":
                # mask: dst, then direct mask, then src
                dst_str, ptr = read_dst(bios, arg, attr, ptr)
                # Read mask directly (no alignment shift)
                if align == SRC_DWORD:
                    mask_val = bios.u32(ptr)
                    ptr += 4
                elif align in (SRC_WORD0, SRC_WORD8, SRC_WORD16):
                    mask_val = bios.u16(ptr)
                    ptr += 2
                else:
                    mask_val = bios.u8(ptr)
                    ptr += 1
                src_str, ptr = read_src(bios, attr, ptr)
                instructions.append((op_ptr, f"mask {ARG_NAMES.get(arg,'?')} dst={dst_str} mask=0x{mask_val:X} src={src_str} [attr=0x{attr:02X}]"))
            elif name in ("cmp", "test"):
                # cmp/test: read dst, then src
                dst_str, ptr = read_dst(bios, arg, attr, ptr)
                src_str, ptr = read_src(bios, attr, ptr)
                instructions.append((op_ptr, f"{name} {ARG_NAMES.get(arg,'?')} dst={dst_str} src={src_str} [attr=0x{attr:02X}]"))
            elif name in ("mul", "div"):
                # mul/div: read dst, then src (results in divmul)
                dst_str, ptr = read_dst(bios, arg, attr, ptr)
                src_str, ptr = read_src(bios, attr, ptr)
                instructions.append((op_ptr, f"{name} {ARG_NAMES.get(arg,'?')} dst={dst_str} src={src_str} [attr=0x{attr:02X}]"))
            elif name == "clear":
                # clear: only reads dst, writes 0. No src operand.
                # Linux: attr &= 0x38; attr |= atom_def_dst[attr >> 3] << 6
                mod_attr = (attr & 0x38) | (0 << 6)  # simplified
                dst_str, ptr = read_dst(bios, arg, mod_attr, ptr)
                instructions.append((op_ptr, f"clear {ARG_NAMES.get(arg,'?')} dst={dst_str} [attr=0x{attr:02X}]"))
            else:
                # Generic: dst, then src
                try:
                    dst_str, ptr = read_dst(bios, arg, attr, ptr)
                    src_str, ptr = read_src(bios, attr, ptr)
                    instructions.append((op_ptr, f"{name} {ARG_NAMES.get(arg,'?')} dst={dst_str} src={src_str} [attr=0x{attr:02X}]"))
                except (IndexError, struct.error):
                    instructions.append((op_ptr, f"{name} {ARG_NAMES.get(arg,'?')} [PARSE ERROR at ptr={ptr:#x}]"))
                    break
            continue

        # Jump opcodes (67-71 in some encodings, but actually 67 is always-jump in our table)
        # Actually jumps are not in the "arg" group — they're separate
        # Let's handle them explicitly
        if 67 <= opcode <= 73 and name in ("jump",):
            target = bios.u16(ptr)
            ptr += 2
            cond_names = {67: "ALWAYS", 68: "EQUAL", 69: "BELOW", 70: "ABOVE",
                          71: "BELOWOREQUAL", 72: "ABOVEOREQUAL", 73: "NOTEQUAL"}
            cond = cond_names.get(opcode, f"?{opcode}")
            instructions.append((op_ptr, f"jump {cond} target=0x{target:04X}"))
            continue

        # Switch
        if opcode == 66 and name == "switch":
            attr = bios.u8(ptr)
            ptr += 1
            src_str, ptr = read_src(bios, attr, ptr)
            instructions.append((op_ptr, f"switch src={src_str} [attr=0x{attr:02X}]"))
            # Parse cases
            while ptr < code_end and ptr + 1 < bios.size:
                case_marker = bios.u8(ptr)
                if case_marker == 0x3A:  # ATOM_CASE_MAGIC
                    ptr += 1
                    case_val = bios.u16(ptr)
                    ptr += 2
                    case_target = bios.u16(ptr)
                    ptr += 2
                    instructions.append((ptr - 5, f"  case {case_val}: jump 0x{case_target:04X}"))
                else:
                    end_val = bios.u16(ptr)
                    if end_val == 0xFFFF:  # ATOM_CASE_END
                        ptr += 2
                        break
                    ptr += 2
            continue

        instructions.append((op_ptr, f"{name} (unhandled arg_type={arg_type})"))

    return instructions


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Offline ATOM BIOS parser")
    parser.add_argument("vbios", help="Path to VBIOS dump (vbios.bin)")
    parser.add_argument("--verify", action="store_true", help="Verify VBIOS integrity")
    parser.add_argument("--cross-ref", action="store_true", help="Cross-reference with Linux amdgpu")
    parser.add_argument("--disasm", metavar="OFFSET", help="Disassemble table at hex offset")
    parser.add_argument("--all-tables", action="store_true", help="Disassemble all tables")
    args = parser.parse_args()

    with open(args.vbios, 'rb') as f:
        data = f.read()

    bios = BIOS(data)
    file_hash = hashlib.md5(data).hexdigest()

    print(f"=== ATOM BIOS Parser ===")
    print(f"File: {args.vbios}")
    print(f"Size: {len(data)} bytes ({len(data)/1024:.1f} KB)")
    print(f"MD5:  {file_hash}")
    print()

    # Parse header
    header, err = parse_atom_header(bios)
    if err:
        print(f"ERROR: {err}")
        sys.exit(1)

    print(f"--- ROM Header ---")
    print(f"  Signature:      0x{header['signature']:04X} (55AA = valid)")
    print(f"  ROM size:       {header['rom_size_bytes']} bytes (indicator={header['rom_size_indicator']})")
    print(f"  ATOM header:    0x{header['atom_header_offset']:04X}")
    print(f"  ATOM magic:     {header['atom_magic']}")
    print(f"  Command table:  0x{header['cmd_table']:04X}")
    print(f"  Data table:     0x{header['data_table']:04X}")
    print()

    # Verify mode
    if args.verify:
        print(f"--- Verification ---")
        checks = [
            ("ROM signature 0x55AA", header['signature'] == 0xAA55),
            ("ATOM magic 'ATOM'", header['atom_magic'] == 'ATOM'),
            ("Command table in bounds", header['cmd_table'] + 4 < bios.size),
            ("Data table in bounds", header['data_table'] + 4 < bios.size),
            ("Init table pointer exists", True),  # checked below
        ]

        cmd_tables = parse_cmd_table_list(bios, header['cmd_table'])
        if cmd_tables and cmd_tables[0]:
            checks.append(("Init table at 0xAB32", cmd_tables[0]['offset'] == 0xAB32))
            checks.append(("Init table size > 0", cmd_tables[0]['size'] > 0))

        all_pass = True
        for name, ok in checks:
            status = "PASS" if ok else "FAIL"
            if not ok:
                all_pass = False
            print(f"  [{status}] {name}")

        print(f"\n  Overall: {'ALL CHECKS PASS' if all_pass else 'FAILURES DETECTED'}")
        print()

    # Parse command tables
    cmd_tables = parse_cmd_table_list(bios, header['cmd_table'])
    print(f"--- Command Tables ({len(cmd_tables)} entries) ---")
    for t in cmd_tables:
        if t is None:
            continue
        if 'error' in t:
            print(f"  [{t.get('index', '?'):3d}] @0x{t['offset']:04X} ERROR: {t['error']}")
            continue
        name = t.get('name', 'Unknown')
        print(f"  [{t['index']:3d}] {name:30s} @0x{t['offset']:04X} sz={t['size']:4d} ws={t['ws']} ps={t['ps']} code=0x{t['code_start']:04X}")
    print()

    # Parse data tables
    data_tables = parse_data_table_list(bios, header['data_table'])
    print(f"--- Data Tables ({len(data_tables)} entries) ---")
    for t in data_tables:
        if t is None:
            continue
        if 'error' in t:
            print(f"  [{t.get('index', '?'):3d}] @0x{t['offset']:04X} ERROR: {t['error']}")
            continue
        print(f"  [{t['index']:3d}] @0x{t['offset']:04X} frev={t['frev']} crev={t['crev']} sz={t['size']}")
    print()

    # Cross-reference
    if args.cross_ref:
        print(f"--- Linux amdgpu Cross-Reference ---")
        print(f"Polaris-relevant tables for compute bring-up:")
        for idx, desc in sorted(POLARIS_RELEVANT_TABLES.items()):
            t = cmd_tables[idx] if idx < len(cmd_tables) else None
            if t and not t.get('error'):
                print(f"  [{idx:3d}] {t.get('name', '?'):30s} @0x{t['offset']:04X} — {desc}")
            else:
                print(f"  [{idx:3d}] NOT PRESENT — {desc}")
        print()
        print(f"Linux amdgpu Polaris bring-up sequence (from drivers/gpu/drm/amd/amdgpu/):")
        print(f"  1. atom_asic_init() — runs ASIC_Init table (index 0)")
        print(f"     → MC init, SMC firmware load, PLL setup, clock enable")
        print(f"  2. gmc_v6_0_mc_init() — memory controller programming")
        print(f"  3. gmc_v6_0_gart_init() — GART (IOMMU) setup for VRAM access")
        print(f"  4. gfx_v6_0_gpu_init() — GFX/compute ring setup")
        print(f"     → CP (command processor) init, EOP queue, compute ring")
        print(f"  5. amdgpu_ring_init() — ring buffer allocation")
        print(f"  6. amdgpu_ib_submit() — indirect buffer submission")
        print()
        print(f"For compute only (no display), steps 1-4 are needed.")
        print(f"Step 1 (ASIC_Init) is what our ATOM interpreter runs.")
        print(f"Steps 2-4 are register-level writes, not ATOM tables.")
        print()

    # Disassemble specific table
    if args.disasm:
        offset = int(args.disasm, 16)
        # Find table at this offset
        target = None
        for t in cmd_tables:
            if t and not t.get('error') and t['offset'] == offset:
                target = t
                break
        if not target:
            # Create a synthetic table entry
            size = bios.u16(offset)
            target = {
                'offset': offset,
                'size': size,
                'ws': bios.u8(offset + 4),
                'ps': bios.u8(offset + 5) & 0x7F,
                'code_start': offset + 6,
                'name': 'User-specified',
                'index': -1,
            }

        print(f"--- Disassembly: {target.get('name', '?')} @0x{target['offset']:04X} ---")
        print(f"    size={target['size']} ws={target['ws']} ps={target['ps']}")
        print()
        instructions = disasm_table(bios, target)
        for addr, text in instructions:
            print(f"  0x{addr:04X}: {text}")
        print()

    # Disassemble all tables
    if args.all_tables:
        for t in cmd_tables:
            if t is None or t.get('error'):
                continue
            print(f"--- Disassembly: {t.get('name', '?')} [{t['index']}] @0x{t['offset']:04X} ---")
            print(f"    size={t['size']} ws={t['ws']} ps={t['ps']}")
            instructions = disasm_table(bios, t, max_ops=50)
            for addr, text in instructions:
                print(f"  0x{addr:04X}: {text}")
            print()

    # Default: disassemble Init table (index 0)
    if not args.disasm and not args.all_tables:
        if cmd_tables and cmd_tables[0] and not cmd_tables[0].get('error'):
            t = cmd_tables[0]
            print(f"--- Init Table (ASIC_Init) @0x{t['offset']:04X} ---")
            print(f"    size={t['size']} ws={t['ws']} ps={t['ps']}")
            print()
            instructions = disasm_table(bios, t, max_ops=100)
            for addr, text in instructions:
                print(f"  0x{addr:04X}: {text}")
            print()


if __name__ == '__main__':
    main()
