#!/usr/bin/env python3
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
phase=json.load(open(root/'evidence/smc/smc-phase2-proof.json'))
tele=json.load(open(root/'evidence/smc/smc-telemetry-proof.json'))
bar=json.load(open(root/'evidence/smc/post-smc-bar0-vram-proof.json'))
errors=[]
if phase.get('result')!='PASS_SMC_STARTED': errors.append('phase2 result')
a=phase.get('analysis',{})
if not a.get('smcRunning'): errors.append('SMC not running')
if not a.get('firmwareInterruptsEnabled'): errors.append('firmware interrupts not enabled')
pc=int(a.get('pc','0x0'),16)
if not (0x20100 <= pc < 0xffffff00): errors.append(f'PC out of firmware range: {pc:x}')
if tele.get('result')!='PASS_SMC_TELEMETRY': errors.append('telemetry result')
ta=tele.get('analysis',{})
if not ta.get('clockResponsesPass'): errors.append('clock query response')
if not (ta.get('sclkUnits10kHz',0)>0 and ta.get('mclkUnits10kHz',0)>0): errors.append('zero clock telemetry')
if not ta.get('smcRunningAfter'): errors.append('SMC stopped after telemetry')
if bar.get('result')!='PASS_BAR0_VRAM_APERTURE': errors.append('BAR0 result')
if not all(t.get('pass') for t in bar.get('tests',[])): errors.append('BAR0 test mismatch')
out={'result':'PASS_SMC_EVIDENCE' if not errors else 'FAIL_SMC_EVIDENCE','errors':errors,'inputs':['evidence/smc/smc-phase2-proof.json','evidence/smc/smc-telemetry-proof.json','evidence/smc/post-smc-bar0-vram-proof.json'],'summary':{'pc':a.get('pc'),'sclkMHzApprox':ta.get('sclkMHzApprox'),'mclkMHzApprox':ta.get('mclkMHzApprox'),'bar0Offsets':[t.get('offset') for t in bar.get('tests',[])]}}
p=root/'evidence/smc/guard-smc-evidence.json'
p.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps(out,indent=2))
sys.exit(0 if not errors else 1)
