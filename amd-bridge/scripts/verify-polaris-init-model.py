#!/usr/bin/env python3
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / 'amd-bridge/reference/polaris-init-model.json'
ATOM_PATH = ROOT / 'evidence/vbios/atom-tables.json'
FW_MANIFEST_PATH = ROOT / 'amd-bridge/firmware/manifest.json'

errors = []

def fail(msg):
    errors.append(msg)

def hx(value):
    try:
        return int(str(value), 16)
    except Exception:
        return None

if not MODEL_PATH.exists():
    fail(f'missing model: {MODEL_PATH}')
    print('\n'.join(errors))
    sys.exit(1)

model = json.loads(MODEL_PATH.read_text())
if model.get('schema') != 'vulcan.polaris-init-model.v1':
    fail('unexpected schema')
if model.get('device_binding', {}).get('pci_vendor_device') != '0x67df1002':
    fail('model is not bound to observed PCI identity 0x67df1002')
if model.get('device_binding', {}).get('observed_revision') != '0xcf':
    fail('model is not bound to observed revision 0xcf')

required_phases = ['P0','P1','P2','P3','P4','P5','P6','P7']
phases = model.get('phases', [])
if [p.get('id') for p in phases] != required_phases:
    fail('phase ordering is missing or incorrect')
for p in phases:
    if not p.get('operations') and p.get('id') not in {'P0','P1','P5'}:
        fail(f"phase {p.get('id')} has no operations")
    if not p.get('success_evidence'):
        fail(f"phase {p.get('id')} has no success evidence")

regs = model.get('registers', {})
required_regs = {
    'mmGRBM_STATUS': 0x8010,
    'mmGRBM_STATUS2': 0x8008,
    'mmSRBM_STATUS': 0x0e50,
    'mmMC_SEQ_MISC0': 0x2a00,
    'mmMC_SEQ_SUP_CNTL': 0x28c8,
    'mmMC_SEQ_SUP_PGM': 0x28cc,
    'mmSMC_IND_INDEX_11': 0x06b0,
    'mmSMC_IND_DATA_11': 0x06b4,
    'mmSMC_MESSAGE_0': 0x0250,
    'mmSMC_RESP_0': 0x0254,
    'mmCP_RB0_BASE': 0xc100,
    'mmCP_RB0_CNTL': 0xc104,
    'mmCP_RB0_WPTR': 0xc114,
    'mmCP_MEC_CNTL': 0x8234,
}
for name, expected in required_regs.items():
    actual = hx(regs.get(name, {}).get('byte_offset', ''))
    if actual != expected:
        fail(f'{name} byte offset expected {expected:#x}, got {actual!r}')

for name, rec in regs.items():
    off = hx(rec.get('byte_offset',''))
    idx = hx(rec.get('index',''))
    if idx is None or off is None or idx * 4 != off:
        fail(f'{name} index/byte conversion invalid')
    if off % 4 or off >= 0x40000:
        fail(f'{name} byte offset invalid for BAR5: {off!r}')

smc = model.get('smc_indirect_registers', {})
for name in ['ixSMC_SYSCON_RESET_CNTL','ixSMC_SYSCON_CLOCK_CNTL_0','ixSMU_STATUS','ixFIRMWARE_FLAGS','ixRCU_UC_EVENTS','ixSMC_PC_C','ixSMU_FIRMWARE','ixCG_ACLK_CNTL']:
    if name not in smc:
        fail(f'missing SMC indirect register {name}')

seqs = model.get('golden_register_sequences', {})
expected_counts = {
    'gmc_v8_0_polaris10': 5,
    'gfx_v8_0_polaris10_specific': 17,
    'gfx_v8_0_polaris10_common': 8,
    'sdma_v3_0_polaris10': 10,
}
for name, count in expected_counts.items():
    entries = seqs.get(name, [])
    if len(entries) != count:
        fail(f'{name} expected {count} entries, got {len(entries)}')
    for e in entries:
        off = hx(e.get('register_byte_offset',''))
        mask = hx(e.get('mask',''))
        val = hx(e.get('value',''))
        if off is None or off % 4 or off >= 0x40000:
            fail(f'{name} bad register offset in entry {e}')
        if mask is None or val is None:
            fail(f'{name} bad mask/value in entry {e}')

p5 = next((p for p in phases if p.get('id') == 'P5'), {})
joined = '\n'.join(p5.get('operations_non_protection_mode', [])) + '\n' + '\n'.join(p5.get('operations_after_boot', []))
for needle in ['0x20000', 'AUTO_INCREMENT_IND_11', 'E0 00 80 40', 'PPSMC_MSG_LoadUcodes', 'UcodeLoadStatus']:
    if needle not in joined:
        fail(f'SMU phase missing {needle}')

p3 = next((p for p in phases if p.get('id') == 'P3'), {})
mc = '\n'.join(p3.get('mc_microcode_sequence', []))
for needle in ['MC_SEQ_SUP_CNTL = 8', 'MC_SEQ_SUP_CNTL = 10', 'MC_SEQ_SUP_CNTL = 4', 'MC_SEQ_SUP_CNTL = 1', '0x80']:
    if needle not in mc:
        fail(f'MC sequence missing {needle}')

if model.get('real_mmio_trace', {}).get('status') != 'not_captured':
    fail('real MMIO trace status should be explicitly not_captured')
if model.get('real_mmio_trace', {}).get('blocking') is not False:
    fail('real MMIO trace must be explicitly non-blocking')

if not ATOM_PATH.exists():
    fail(f'missing ATOM evidence: {ATOM_PATH}')
else:
    atom = json.loads(ATOM_PATH.read_text())
    if not atom.get('validation', {}).get('ok'):
        fail('ATOM evidence validation is not ok')
    gfx = atom.get('decoded_tables', {}).get('GFX_Info', {})
    if gfx.get('cu_count') not in {36, '36'} and gfx.get('compute_unit_count') not in {36, '36'}:
        keys = json.dumps(gfx)
        if '36' not in keys:
            fail('ATOM GFX evidence does not appear to contain 36 CU fact')

if not FW_MANIFEST_PATH.exists():
    fail(f'missing firmware manifest: {FW_MANIFEST_PATH}')
else:
    manifest_text = FW_MANIFEST_PATH.read_text()
    for name in ['polaris10_mc.bin','polaris10_smc.bin','polaris10_rlc.bin','polaris10_mec.bin','polaris10_mec2.bin','polaris10_sdma.bin','polaris10_sdma1.bin']:
        if name not in manifest_text:
            fail(f'firmware manifest missing {name}')

if errors:
    print('POLARIS_INIT_MODEL_FAIL')
    for e in errors:
        print('ERROR:', e)
    sys.exit(1)
print('model schema and ordering OK')
print('register offsets OK')
print('golden register extraction OK')
print('SMU/MC sequence guardrails OK')
print('ATOM and firmware evidence links OK')
print('POLARIS_INIT_MODEL_PASS')
