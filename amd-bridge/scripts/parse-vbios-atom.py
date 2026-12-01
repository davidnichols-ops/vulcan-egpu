#!/usr/bin/env python3
"""Parse the Polaris ATOM VBIOS tables needed for memory/power initialization.

This is a structural parser, not an ATOM bytecode interpreter.  It validates the
legacy PCI expansion ROM image, walks the master command/data tables, decodes the
Polaris-specific data tables Linux amdgpu consumes, and emits stable JSON that
can be diffed or used by later initialization code.
"""

import argparse
import hashlib
import json
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

COMMAND_TABLES = [
    'ASIC_Init', 'GetDisplaySurfaceSize', 'ASIC_RegistersInit', 'VRAM_BlockVenderDetection',
    'DIGxEncoderControl', 'MemoryControllerInit', 'EnableCRTCMemReq', 'MemoryParamAdjust',
    'DVOEncoderControl', 'GPIOPinControl', 'SetEngineClock', 'SetMemoryClock', 'SetPixelClock',
    'EnableDispPowerGating', 'ResetMemoryDLL', 'ResetMemoryDevice', 'MemoryPLLInit',
    'AdjustDisplayPll', 'AdjustMemoryController', 'EnableASIC_StaticPwrMgt', 'SetUniphyInstance',
    'DAC_LoadDetection', 'LVTMAEncoderControl', 'HW_Misc_Operation', 'DAC1EncoderControl',
    'DAC2EncoderControl', 'DVOOutputControl', 'CV1OutputControl', 'GetConditionalGoldenSetting',
    'SMC_Init', 'PatchMCSetting', 'MC_SEQ_Control', 'Gfx_Harvesting', 'EnableScaler', 'BlankCRTC',
    'EnableCRTC', 'GetPixelClock', 'EnableVGA_Render', 'GetSCLKOverMCLKRatio', 'SetCRTC_Timing',
    'SetCRTC_OverScan', 'GetSMUClockInfo', 'SelectCRTC_Source', 'EnableGraphSurfaces',
    'UpdateCRTC_DoubleBufferRegisters', 'LUT_AutoFill', 'SetDCEClock', 'GetMemoryClock',
    'GetEngineClock', 'SetCRTC_UsingDTDTiming', 'ExternalEncoderControl', 'LVTMAOutputControl',
    'VRAM_BlockDetectionByStrap', 'MemoryCleanUp', 'ProcessI2cChannelTransaction',
    'WriteOneByteToHWAssistedI2C', 'ReadHWAssistedI2CStatus', 'SpeedFanControl',
    'PowerConnectorDetection', 'MC_Synchronization', 'ComputeMemoryEnginePLL', 'Gfx_Init',
    'VRAM_GetCurrentInfoBlock', 'DynamicMemorySettings', 'MemoryTraining',
    'EnableSpreadSpectrumOnPPLL', 'TMDSAOutputControl', 'SetVoltage', 'DAC1OutputControl',
    'ReadEfuseValue', 'ComputeMemoryClockParam', 'ClockSource', 'MemoryDeviceInit',
    'GetDispObjectInfo', 'DIG1EncoderControl', 'DIG2EncoderControl', 'DIG1TransmitterControl',
    'DIG2TransmitterControl', 'ProcessAuxChannelTransaction', 'DPEncoderService', 'GetVoltageInfo'
]

DATA_TABLES = [
    'UtilityPipeLine', 'MultimediaCapabilityInfo', 'MultimediaConfigInfo', 'StandardVESA_Timing',
    'FirmwareInfo', 'PaletteData', 'LCD_Info', 'DIGTransmitterInfo', 'SMU_Info',
    'SupportedDevicesInfo', 'GPIO_I2C_Info', 'VRAM_UsageByFirmware', 'GPIO_Pin_LUT',
    'VESA_ToInternalModeLUT', 'GFX_Info', 'PowerPlayInfo', 'GPUVirtualizationInfo',
    'SaveRestoreInfo', 'PPLL_SS_Info', 'OemInfo', 'XTMDS_Info', 'MclkSS_Info', 'Object_Header',
    'IndirectIOAccess', 'MC_InitParameter', 'ASIC_VDDC_Info', 'ASIC_InternalSS_Info',
    'TV_VideoMode', 'VRAM_Info', 'MemoryTrainingInfo', 'IntegratedSystemInfo',
    'ASIC_ProfilingInfo', 'VoltageObjectInfo', 'PowerSourceInfo', 'ServiceInfo'
]

MEMORY_TYPES = {
    0x50: 'GDDR5',
}
MEMORY_VENDORS = {
    0x1: 'Samsung', 0x2: 'Infineon/Qimonda', 0x3: 'Elpida', 0x4: 'Etron',
    0x5: 'Nanya', 0x6: 'Hynix', 0x7: 'Mosel', 0x8: 'Winbond', 0x9: 'ESMT',
    0xF: 'Micron',
}


def u8(rom, off): return rom[off]
def u16(rom, off): return struct.unpack_from('<H', rom, off)[0]
def s16(rom, off): return struct.unpack_from('<h', rom, off)[0]
def u32(rom, off): return struct.unpack_from('<I', rom, off)[0]
def sha256(data): return hashlib.sha256(data).hexdigest()
def hx(value): return f'0x{value:x}'
def clk_mhz(value_10khz): return round(value_10khz / 100.0, 3)


def table_header(rom, off):
    size, frev, crev = struct.unpack_from('<HBB', rom, off)
    if size < 4 or off + size > len(rom):
        raise ValueError(f'invalid table header at {off:#x}: size {size}')
    return {'offset': off, 'offset_hex': hx(off), 'size': size,
            'format_revision': frev, 'content_revision': crev,
            'sha256': sha256(rom[off:off + size])}


def parse_master(rom, master_off, names):
    hdr = table_header(rom, master_off)
    entries = []
    max_entries = (hdr['size'] - 4) // 2
    for index in range(min(len(names), max_entries)):
        ptr = u16(rom, master_off + 4 + index * 2)
        entry = {'index': index, 'name': names[index], 'present': bool(ptr), 'table_offset_hex': hx(ptr) if ptr else None}
        if ptr:
            try:
                th = table_header(rom, ptr)
                entry.update({
                    'size': th['size'],
                    'format_revision': th['format_revision'],
                    'content_revision': th['content_revision'],
                    'sha256': th['sha256'],
                })
            except ValueError as exc:
                entry['parse_error'] = str(exc)
        entries.append(entry)
    hdr['entries'] = entries
    hdr['present_entries'] = sum(1 for e in entries if e['present'])
    return hdr


def data_table_map(master):
    return {e['name']: e for e in master['entries'] if e.get('present') and 'parse_error' not in e}


def parse_firmware_info(rom, off):
    # ATOM_FIRMWARE_INFO_V2_2, packed, exactly 108 bytes for this Polaris ROM.
    out = {
        'firmware_revision_raw': u32(rom, off + 4),
        'default_engine_clock_raw': u32(rom, off + 8),
        'default_memory_clock_raw': u32(rom, off + 12),
        'spll_output_freq_raw': u32(rom, off + 16),
        'gpupll_output_freq_raw': u32(rom, off + 20),
        'max_pixel_clock_pll_output_raw': u32(rom, off + 32),
        'binary_altered_info': u32(rom, off + 36),
        'default_disp_engine_clock_raw': u32(rom, off + 40),
        'min_allowed_backlight_level': u8(rom, off + 45),
        'boot_up_vddc_voltage_mv': u16(rom, off + 46),
        'lcd_min_pixel_clock_pll_output_mhz': u16(rom, off + 48),
        'lcd_max_pixel_clock_pll_output_mhz': u16(rom, off + 50),
        'min_pixel_clock_pll_output_raw': u32(rom, off + 56),
        'remote_display_config': u8(rom, off + 60),
        'min_pixel_clock_pll_input_raw': u16(rom, off + 74),
        'max_pixel_clock_pll_input_raw': u16(rom, off + 76),
        'boot_up_vddci_voltage_mv': u16(rom, off + 78),
        'firmware_capability': u16(rom, off + 80),
        'core_reference_clock_raw': u16(rom, off + 82),
        'memory_reference_clock_raw': u16(rom, off + 84),
        'uniphy_dp_mode_ext_clock_raw': u16(rom, off + 86),
        'memory_module_id': u8(rom, off + 88),
        'cooling_solution_id': u8(rom, off + 89),
        'product_branding_raw': u8(rom, off + 90),
        'boot_up_mvddc_voltage_mv': u16(rom, off + 92),
        'boot_up_vddgfx_voltage_mv': u16(rom, off + 94),
    }
    for key in list(out):
        if key.endswith('_raw') and ('clock' in key or 'freq' in key):
            out[key[:-4] + '_mhz'] = clk_mhz(out[key])
    out['firmware_capability_hex'] = hx(out['firmware_capability'])
    out['binary_altered_info_hex'] = hx(out['binary_altered_info'])
    return out

def parse_gfx_info(rom, off):
    fields = struct.unpack_from('<8B', rom, off + 4)
    names = ['gfx_ip_min_ver', 'gfx_ip_maj_ver', 'max_shader_engines', 'max_tile_pipes',
             'max_cu_per_sh', 'max_sh_per_se', 'max_backends_per_se', 'max_texture_channel_caches']
    out = dict(zip(names, fields))
    out['max_compute_units_derived'] = out['max_shader_engines'] * out['max_sh_per_se'] * out['max_cu_per_sh']
    return out


def parse_vram_usage(rom, off):
    start = u32(rom, off + 4)
    firmware_kb = u16(rom, off + 8)
    third = u16(rom, off + 10)
    return {
        'start_addr_used_by_firmware': start,
        'start_addr_used_by_firmware_hex': hx(start),
        'firmware_use_kb': firmware_kb,
        'third_field_raw': third,
        'fb_used_by_driver_kb_if_v1_5': third,
    }


def parse_smu_info(rom, off):
    count, smu_ver, share, _reserved = struct.unpack_from('<4B', rom, off + 4)
    entries = []
    pos = off + 8
    for _ in range(count):
        max_sclk, vco, postdiv, pcc, trans_upper, trans_lower = struct.unpack_from('<IBBHHH', rom, pos)
        entries.append({
            'max_sclk_raw': max_sclk,
            'max_sclk_mhz': clk_mhz(max_sclk),
            'vco_setting': vco,
            'postdiv': postdiv,
            'fcw_pcc': pcc,
            'fcw_trans_upper': trans_upper,
            'rcw_trans_lower': trans_lower,
        })
        pos += 12
    return {'sclk_entry_count': count, 'smu_version_raw': smu_ver,
            'smu_version_hex': hx(smu_ver), 'share_power_source': share, 'sclk_fcw_ranges': entries}


def parse_voltage_lookup(rom, off):
    rev, count = struct.unpack_from('<BB', rom, off)
    entries = []
    pos = off + 2
    for idx in range(count):
        vdd, cac_low, cac_mid, cac_high = struct.unpack_from('<HHHH', rom, pos)
        entries.append({'index': idx, 'vdd_mv': vdd, 'cac_low': cac_low, 'cac_mid': cac_mid, 'cac_high': cac_high})
        pos += 8
    return {'revision': rev, 'entries': entries}


def parse_mclk_dependency(rom, off):
    rev, count = struct.unpack_from('<BB', rom, off)
    entries = []
    pos = off + 2
    for idx in range(count):
        vddc_ind, vddci, vddgfx_off, mvdd, mclk, reserved = struct.unpack_from('<BHHHIH', rom, pos)
        entries.append({'index': idx, 'vddc_index': vddc_ind, 'vddci_mv': vddci,
                        'vddgfx_offset_mv': vddgfx_off, 'mvdd_mv': mvdd,
                        'mclk_raw': mclk, 'mclk_mhz': clk_mhz(mclk), 'reserved': reserved})
        pos += 13
    return {'revision': rev, 'entries': entries}


def parse_sclk_dependency(rom, off):
    rev, count = struct.unpack_from('<BB', rom, off)
    polaris = rev >= 1
    entry_size = 15 if polaris else 11
    entries = []
    pos = off + 2
    for idx in range(count):
        vdd_ind, vddc_off, sclk, edc, temp, cks = struct.unpack_from('<BHIHBB', rom, pos)
        sclk_offset = u32(rom, pos + 11) if polaris else None
        entries.append({'index': idx, 'vdd_index': vdd_ind, 'vddc_offset_mv_signed': struct.unpack('<h', struct.pack('<H', vddc_off))[0],
                        'sclk_raw': sclk, 'sclk_mhz': clk_mhz(sclk), 'edc_current': edc,
                        'reliability_temperature_c': temp, 'cks_voffset_disable_raw': cks,
                        'cks_disabled': bool(cks & 0x80), 'sclk_offset_raw': sclk_offset})
        pos += entry_size
    return {'revision': rev, 'format': 'polaris' if polaris else 'tonga', 'entries': entries}


def parse_pcie_table(rom, off):
    rev, count = struct.unpack_from('<BB', rom, off)
    polaris = rev >= 1
    entry_size = 8 if polaris else 4
    entries = []
    pos = off + 2
    for idx in range(count):
        gen, lanes, r0, r1 = struct.unpack_from('<BBBB', rom, pos)
        sclk = u32(rom, pos + 4) if polaris else None
        entries.append({'index': idx, 'pcie_gen_speed': gen, 'pcie_lane_width': lanes,
                        'reserved': [r0, r1], 'pcie_sclk_raw': sclk,
                        'pcie_sclk_mhz': clk_mhz(sclk) if sclk is not None else None})
        pos += entry_size
    return {'revision': rev, 'format': 'polaris10' if polaris else 'tonga', 'entries': entries}


def parse_state_array(rom, off):
    rev, count = struct.unpack_from('<BB', rom, off)
    entries = []
    pos = off + 2
    for idx in range(count):
        raw = rom[pos:pos + 20]
        engine_hi, engine_lo, mem_hi, mem_lo, pcie_gen_lo, pcie_gen_hi, lane_lo, lane_hi = struct.unpack_from('<8B', raw, 0)
        classification, caps, classification2 = struct.unpack_from('<HIH', raw, 8)
        entries.append({'index': idx, 'engine_clock_index_pair': [engine_hi, engine_lo],
                        'memory_clock_index_pair': [mem_hi, mem_lo],
                        'pcie_gen_index_pair': [pcie_gen_lo, pcie_gen_hi],
                        'pcie_lane_index_pair': [lane_lo, lane_hi],
                        'classification': classification, 'classification_hex': hx(classification),
                        'caps_and_settings': caps, 'caps_and_settings_hex': hx(caps),
                        'classification2': classification2,
                        'boot_state': bool(classification & 0x0008),
                        'thermal_state': bool(classification & 0x0010)})
        pos += 20
    return {'revision': rev, 'entries': entries}


def parse_fan_table(rom, off):
    rev = u8(rom, off)
    # The v9/Fiji layout is what Polaris10 commonly carries.  Decode the stable leading fields.
    vals = struct.unpack_from('<BBHHHHHHHBHHHIBB', rom, off)
    keys = ['revision', 'temperature_hysteresis', 't_min_centi_c', 't_med_centi_c', 't_high_centi_c',
            'pwm_min_centi_percent', 'pwm_med_centi_percent', 'pwm_high_centi_percent', 't_max_centi_c',
            'fan_control_mode', 'fan_pwm_max_centi_percent', 'fan_output_sensitivity', 'fan_rpm_max',
            'min_fan_sclk_acoustic_limit_raw', 'target_temperature_c', 'minimum_pwm_limit']
    out = dict(zip(keys, vals))
    out['t_min_c'] = out['t_min_centi_c'] / 100.0
    out['t_med_c'] = out['t_med_centi_c'] / 100.0
    out['t_high_c'] = out['t_high_centi_c'] / 100.0
    out['t_max_c'] = out['t_max_centi_c'] / 100.0
    return out


def parse_powerplay(rom, off):
    # Packed ATOM_Tonga/PPTable-v1 layout used by Polaris10.  Subtable offsets are table-relative.
    p = {
        'table_revision': u8(rom, off + 4),
        'header_structure_size': u16(rom, off + 5),
        'golden_ppid': u32(rom, off + 7),
        'golden_revision': u32(rom, off + 11),
        'format_id': u16(rom, off + 15),
        'voltage_time_us': u16(rom, off + 17),
        'platform_caps': u32(rom, off + 19),
        'max_overdrive_engine_clock_raw': u32(rom, off + 23),
        'max_overdrive_memory_clock_raw': u32(rom, off + 27),
        'power_control_limit': u16(rom, off + 31),
        'ulv_voltage_offset_mv': u16(rom, off + 33),
    }
    p['platform_caps_hex'] = hx(p['platform_caps'])
    p['max_overdrive_engine_clock_mhz'] = clk_mhz(p['max_overdrive_engine_clock_raw'])
    p['max_overdrive_memory_clock_mhz'] = clk_mhz(p['max_overdrive_memory_clock_raw'])
    cap_bits = {
        'vddgfx_control': 0x1, 'powerplay': 0x2, 'sbios_power_source': 0x4,
        'disable_voltage_island': 0x8, 'hardware_dc': 0x20, 'mvdd_control': 0x1000,
        'vddci_control': 0x8000, 'baco': 0x20000,
        'output_thermal2gpio17': 0x100000, 'combine_pcc_with_thermal': 0x1000000,
        'load_post_production_firmware': 0x2000000,
    }
    p['platform_capabilities_decoded'] = [name for name, bit in cap_bits.items() if p['platform_caps'] & bit]

    sub_offsets = {
        'state_array': 35, 'fan_table': 37, 'thermal_controller': 39, 'reserved': 41,
        'mclk_dependency_table': 43, 'sclk_dependency_table': 45, 'vddc_lookup_table': 47,
        'vddgfx_lookup_table': 49, 'mm_dependency_table': 51, 'vce_state_table': 53,
        'ppm_table': 55, 'powertune_table': 57, 'hard_limit_table': 59,
        'pcie_table': 61, 'gpio_table': 63,
    }
    p['subtable_offsets'] = {}
    for name, field_off in sub_offsets.items():
        rel = u16(rom, off + field_off)
        p['subtable_offsets'][name] = {'relative': rel, 'relative_hex': hx(rel), 'absolute_hex': hx(off + rel) if rel else None}

    parsers = {
        'state_array': parse_state_array,
        'mclk_dependency_table': parse_mclk_dependency,
        'sclk_dependency_table': parse_sclk_dependency,
        'vddc_lookup_table': parse_voltage_lookup,
        'vddgfx_lookup_table': parse_voltage_lookup,
        'pcie_table': parse_pcie_table,
        'fan_table': parse_fan_table,
    }
    p['subtables'] = {}
    for name, parser in parsers.items():
        rel = p['subtable_offsets'][name]['relative']
        if rel:
            try:
                p['subtables'][name] = parser(rom, off + rel)
            except Exception as exc:
                p['subtables'][name] = {'parse_error': str(exc)}
    return p


def parse_dram_data_remap(rom, base, rel, tile_count):
    if not rel:
        return None
    # ATOM_DRAM_DATA_REMAP is 34 packed bytes per MC PHY tile: two byte-remap
    # fields followed by eight 32-bit bit-remap fields.  On this ROM four tiles
    # exactly fill the range up to usMcPhyInitTableOffset.
    entries = []
    for tile in range(tile_count):
        off = base + rel + tile * 34
        vals = struct.unpack_from('<BB8I', rom, off)
        entries.append({
            'tile': tile,
            'byte_remap_ch0': vals[0],
            'byte_remap_ch1': vals[1],
            'bit_remap_ch0': [hx(v) for v in vals[2:6]],
            'bit_remap_ch1': [hx(v) for v in vals[6:10]],
        })
    return {
        'relative_offset': rel,
        'relative_offset_hex': hx(rel),
        'absolute_offset_hex': hx(base + rel),
        'entry_size_bytes': 34,
        'tile_count': tile_count,
        'entries': entries,
    }


def parse_init_reg_block_summary(rom, base, rel):
    if not rel:
        return None
    off = base + rel
    index_size = u16(rom, off)
    data_size = u16(rom, off + 2)
    return {
        'relative_offset': rel, 'relative_offset_hex': hx(rel), 'absolute_offset_hex': hx(off),
        'register_index_table_size': index_size,
        'register_data_block_size': data_size,
        'register_index_entries_including_terminator': index_size // 3 if index_size else 0,
    }


def parse_vram_info(rom, off, table_size):
    out = {
        'memory_adjust_table': parse_init_reg_block_summary(rom, off, u16(rom, off + 4)),
        'memory_clock_patch_table': parse_init_reg_block_summary(rom, off, u16(rom, off + 6)),
        'mc_adjust_per_tile_table': parse_init_reg_block_summary(rom, off, u16(rom, off + 8)),
        'mc_phy_init_table': parse_init_reg_block_summary(rom, off, u16(rom, off + 10)),
        'num_vram_modules': u8(rom, off + 16),
        'memory_clock_patch_table_version': u8(rom, off + 17),
        'vram_module_version': u8(rom, off + 18),
        'mc_phy_tile_num': u8(rom, off + 19),
        'modules': [],
    }
    out['dram_data_remap_table'] = parse_dram_data_remap(
        rom, off, u16(rom, off + 12), out['mc_phy_tile_num'])
    pos = off + 20
    for idx in range(out['num_vram_modules']):
        if pos + 4 > off + table_size:
            out['modules'].append({'index': idx, 'parse_error': 'module starts beyond table'})
            break
        module_size = u16(rom, pos + 4)
        raw = rom[pos:pos + module_size]
        if module_size < 44 or pos + module_size > off + table_size:
            out['modules'].append({'index': idx, 'parse_error': f'invalid module size {module_size}', 'module_size': module_size})
            break
        prefix = struct.unpack_from('<IHHHBBBBBBBBHHBBHHBBBBIII', raw, 0)
        (channel_map, size_field, mc_ram_cfg, enable_channels, ext_memory_id, memory_type,
         channel_num, channel_width, density, bank_col, misc, vrefi, reserved16, memory_size_mb,
         tuning_set_id, row_num, emrs2, emrs3, vendor, refresh, fifo_depth, cdr_bandwidth,
         channel_map_high, bank_map_cfg, reserved32) = prefix
        pn_raw = raw[44:module_size]
        part_number = pn_raw.split(b'\0', 1)[0].decode('ascii', 'replace')
        vendor_code = vendor & 0xF
        out['modules'].append({
            'index': idx,
            'module_size': size_field,
            'channel_map_cfg': channel_map,
            'channel_map_cfg_hex': hx(channel_map),
            'mc_ram_cfg': mc_ram_cfg,
            'mc_ram_cfg_hex': hx(mc_ram_cfg),
            'enable_channels': enable_channels,
            'enable_channels_hex': hx(enable_channels),
            'external_memory_id': ext_memory_id,
            'memory_type_raw': memory_type,
            'memory_type': MEMORY_TYPES.get(memory_type, f'unknown_0x{memory_type:x}'),
            'channel_num': channel_num,
            'channel_width_bits': channel_width,
            'density_raw': density,
            'bank_col_raw': bank_col,
            'misc_raw': misc,
            'memory_size_mb': memory_size_mb,
            'mc_tuning_set_id': tuning_set_id,
            'row_num': row_num,
            'emrs2_value': emrs2,
            'emrs3_value': emrs3,
            'memory_vendor_raw': vendor,
            'memory_vendor_code': vendor_code,
            'memory_vendor': MEMORY_VENDORS.get(vendor_code, f'unknown_0x{vendor_code:x}'),
            'memory_vendor_revision': vendor >> 4,
            'refresh_rate_factor': refresh,
            'fifo_depth': fifo_depth,
            'cdr_bandwidth_raw': cdr_bandwidth,
            'channel_map_cfg_high': channel_map_high,
            'bank_map_cfg': bank_map_cfg,
            'bank_map_cfg_hex': hx(bank_map_cfg),
            'part_number': part_number,
        })
        pos += module_size
    return out


def parse_mc_init_parameter(rom, off, table_size):
    out = {
        'mcu_code_version': u32(rom, off + 4),
        'mcu_code_version_hex': hx(u32(rom, off + 4)),
        'mcu_code_rom_start_addr': u32(rom, off + 8),
        'mcu_code_rom_start_addr_hex': hx(u32(rom, off + 8)),
        'mcu_code_length': u32(rom, off + 12),
        'mc_register_init_table_offset': u16(rom, off + 16),
        'reserved': u16(rom, off + 18),
    }
    rel = out['mc_register_init_table_offset']
    if rel and rel < table_size:
        init_off = off + rel
        out['mc_register_init_table'] = {
            'absolute_offset_hex': hx(init_off),
            'first_entries': [],
        }
        pos = init_off
        # ATOM_REG_INIT_SETTING entries are fixed 6 bytes.  Capture only a small prefix;
        # termination semantics are validated later by the reference model.
        for _ in range(8):
            if pos + 6 > off + table_size:
                break
            reg, val = struct.unpack_from('<HI', rom, pos)
            out['mc_register_init_table']['first_entries'].append({
                'register_index': reg, 'register_index_hex': hx(reg),
                'value': val, 'value_hex': hx(val),
            })
            pos += 6
    return out


def parse_legacy_image(rom):
    if len(rom) < 0x300 or rom[:2] != b'\x55\xaa':
        raise ValueError('missing legacy PCI expansion ROM 55aa signature')
    pcir_off = u16(rom, 0x18)
    if rom[pcir_off:pcir_off + 4] != b'PCIR':
        raise ValueError(f'missing PCIR signature at {pcir_off:#x}')
    image_len = u16(rom, pcir_off + 0x10) * 512
    checksum_ok = image_len <= len(rom) and sum(rom[:image_len]) % 256 == 0
    rom_header_off = u16(rom, 0x48)
    if rom[rom_header_off + 4:rom_header_off + 8] != b'ATOM':
        raise ValueError(f'missing ATOM signature via ROM header pointer {rom_header_off:#x}')

    pcir = {
        'offset': pcir_off, 'offset_hex': hx(pcir_off),
        'vendor_id': u16(rom, pcir_off + 4), 'device_id': u16(rom, pcir_off + 6),
        'vendor_id_hex': hx(u16(rom, pcir_off + 4)), 'device_id_hex': hx(u16(rom, pcir_off + 6)),
        'class_code_hex': hx((rom[pcir_off + 0x0b] << 16) | (rom[pcir_off + 0x0a] << 8) | rom[pcir_off + 0x09]),
        'image_length_bytes': image_len,
        'image_length_checksum_valid': checksum_ok,
        'revision': u16(rom, pcir_off + 0x12),
        'last_image_indicator_raw': u8(rom, pcir_off + 0x15),
    }

    rom_header = {
        'offset': rom_header_off, 'offset_hex': hx(rom_header_off),
        'structure_size': u16(rom, rom_header_off),
        'format_revision': u8(rom, rom_header_off + 2),
        'content_revision': u8(rom, rom_header_off + 3),
        'master_command_table_offset': u16(rom, rom_header_off + 0x1e),
        'master_data_table_offset': u16(rom, rom_header_off + 0x20),
    }
    rom_header['master_command_table_offset_hex'] = hx(rom_header['master_command_table_offset'])
    rom_header['master_data_table_offset_hex'] = hx(rom_header['master_data_table_offset'])

    strings = {}
    for label, start, end in [
        ('build_timestamp', 0x50, 0x60), ('part_number', 0xf4, 0x106), ('board_name', 0x106, 0x110),
        ('interconnect', 0x110, 0x11c), ('memory_type', 0x11c, 0x124), ('config_string', 0x124, 0x179),
        ('atom_version', 0x1a5, 0x1ce), ('config_source', 0x1f6, 0x260),
    ]:
        raw = rom[start:end]
        strings[label] = raw.split(b'\0', 1)[0].decode('ascii', 'replace').strip()

    command_master = parse_master(rom, rom_header['master_command_table_offset'], COMMAND_TABLES)
    data_master = parse_master(rom, rom_header['master_data_table_offset'], DATA_TABLES)
    data_map = data_table_map(data_master)

    decoded = {}
    decoders = {
        'FirmwareInfo': parse_firmware_info,
        'GFX_Info': parse_gfx_info,
        'VRAM_UsageByFirmware': parse_vram_usage,
        'SMU_Info': parse_smu_info,
        'PowerPlayInfo': parse_powerplay,
    }
    for name, decoder in decoders.items():
        entry = data_map.get(name)
        if entry:
            try:
                decoded[name] = decoder(rom, entry['table_offset'] if 'table_offset' in entry else int(entry['table_offset_hex'], 16))
            except Exception as exc:
                decoded[name] = {'parse_error': str(exc)}
    if 'VRAM_Info' in data_map:
        entry = data_map['VRAM_Info']
        try:
            decoded['VRAM_Info'] = parse_vram_info(rom, int(entry['table_offset_hex'], 16), entry['size'])
        except Exception as exc:
            decoded['VRAM_Info'] = {'parse_error': str(exc)}
    if 'MC_InitParameter' in data_map:
        entry = data_map['MC_InitParameter']
        try:
            decoded['MC_InitParameter'] = parse_mc_init_parameter(rom, int(entry['table_offset_hex'], 16), entry['size'])
        except Exception as exc:
            decoded['MC_InitParameter'] = {'parse_error': str(exc)}

    return {
        'pcir': pcir,
        'legacy_strings': strings,
        'rom_header': rom_header,
        'master_command_table': command_master,
        'master_data_table': data_master,
        'decoded_tables': decoded,
    }


def validate(result):
    errors = []
    data_map = data_table_map(result['master_data_table'])
    required_data = ['FirmwareInfo', 'SMU_Info', 'VRAM_UsageByFirmware', 'GFX_Info', 'PowerPlayInfo', 'MC_InitParameter', 'VRAM_Info']
    required_commands = ['ASIC_Init', 'MemoryControllerInit', 'MemoryTraining', 'SetVoltage']
    for name in required_data:
        if name not in data_map:
            errors.append(f'missing required data table {name}')
    command_map = {e['name']: e for e in result['master_command_table']['entries']}
    for name in required_commands:
        if name not in command_map or not command_map[name].get('present'):
            errors.append(f'missing required command table {name}')
    if not result['pcir']['image_length_checksum_valid']:
        errors.append('legacy PCIR image checksum is invalid')
    gfx = result['decoded_tables'].get('GFX_Info', {})
    if gfx and gfx.get('gfx_ip_maj_ver') != 8:
        errors.append(f'expected GFX IP major version 8, got {gfx.get("gfx_ip_maj_ver")}')
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('vbios', nargs='?', default=str(Path(__file__).resolve().parents[2] / 'amd-bridge/vbios.bin'))
    ap.add_argument('--output', default=str(Path(__file__).resolve().parents[2] / 'evidence/vbios/atom-tables.json'))
    ap.add_argument('--strict', action='store_true', help='exit nonzero if required tables are absent or inconsistent')
    args = ap.parse_args()

    path = Path(args.vbios)
    rom = path.read_bytes()
    parsed = parse_legacy_image(rom)
    result = {
        'schema': 'vulcan.vbios-atom.v1',
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'source': {
            'path': str(path),
            'size_bytes': len(rom),
            'sha256': sha256(rom),
        },
        'notes': [
            'Only the legacy PCIR image is parsed; the trailing 6 KiB GOP/UEFI fragment does not carry a separate ATOM master table.',
            'ATOM command tables are bytecode blobs. This parser inventories them but does not interpret bytecode.',
            'PowerPlay clock values are in 10 kHz units; *_mhz fields are derived decimal MHz.',
            'Internal PowerPlay and VRAM_Info subtable offsets are relative to their containing table.',
            'SMC_Init is absent in this Polaris ROM; Linux Polaris SMU bring-up uses external SMC firmware and direct register control rather than that legacy command table.',
        ],
        **parsed,
    }
    errors = validate(result)
    result['validation'] = {'ok': not errors, 'errors': errors}

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')

    pcir = result['pcir']
    gfx = result['decoded_tables'].get('GFX_Info', {})
    pp = result['decoded_tables'].get('PowerPlayInfo', {})
    vram = result['decoded_tables'].get('VRAM_Info', {})
    print(f"wrote {out}")
    print(f"ROM {len(rom)} bytes sha256={result['source']['sha256'][:16]}... pcir={pcir['vendor_id_hex']}:{pcir['device_id_hex']} checksum={'ok' if pcir['image_length_checksum_valid'] else 'BAD'}")
    print(f"command tables: {result['master_command_table']['present_entries']} present; data tables: {result['master_data_table']['present_entries']} present")
    print(f"GFX IP {gfx.get('gfx_ip_maj_ver')}.{gfx.get('gfx_ip_min_ver')} CUs={gfx.get('max_compute_units_derived')}")
    if 'subtables' in pp:
        sclk = pp['subtables'].get('sclk_dependency_table', {}).get('entries', [])
        mclk = pp['subtables'].get('mclk_dependency_table', {}).get('entries', [])
        if sclk:
            print(f"SCLK DPM range: {sclk[0]['sclk_mhz']}..{sclk[-1]['sclk_mhz']} MHz ({len(sclk)} entries)")
        if mclk:
            print(f"MCLK DPM range: {mclk[0]['mclk_mhz']}..{mclk[-1]['mclk_mhz']} MHz ({len(mclk)} entries)")
    if vram.get('modules'):
        m = vram['modules'][0]
        print(f"VRAM module: {m.get('memory_size_mb')} MB {m.get('memory_type')} {m.get('memory_vendor')} {m.get('part_number')}")
    if errors:
        print('validation errors:', file=sys.stderr)
        for error in errors:
            print(f'  - {error}', file=sys.stderr)
    return 1 if args.strict and errors else 0


if __name__ == '__main__':
    sys.exit(main())
