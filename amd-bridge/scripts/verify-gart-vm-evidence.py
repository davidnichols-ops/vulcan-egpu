#!/usr/bin/env python3
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
g=json.load(open(root/'evidence/gmc/gart-vm-proof.json'))
b=json.load(open(root/'evidence/gmc/post-gart-bar0-vram-proof.json'))
t=json.load(open(root/'evidence/smc/smc-telemetry-proof.json'))
e=[]
if g.get('result')!='PASS_GART_VM_INFRASTRUCTURE':e.append('gart result')
if not g.get('analysis',{}).get('infrastructureReady'):e.append('infrastructure gate')
if g.get('analysis',{}).get('endToEndTranslationProven'):e.append('translation overclaimed')
if not all(x.get('pass') for x in g.get('tableZeroVerify',[])):e.append('table zero verify')
if not g.get('testMapping',{}).get('pass'):e.append('pte readback')
if not g.get('registerVerify',{}).get('pass'):e.append('register verify')
if b.get('result')!='PASS_BAR0_VRAM_APERTURE':e.append('post BAR0')
if t.get('result')!='PASS_SMC_TELEMETRY':e.append('post SMC telemetry')
out={'result':'PASS_GART_VM_EVIDENCE' if not e else 'FAIL_GART_VM_EVIDENCE','errors':e,'scope':'GPUVM/GART infrastructure only; no translated DMA proof until CP/SDMA engine exists','summary':{'tableMcAddress':g.get('layout',{}).get('tableMcAddress'),'gartRange':[g.get('layout',{}).get('gartStart'),g.get('layout',{}).get('gartEnd')],'testPte':g.get('testMapping',{}).get('pte')}}
p=root/'evidence/gmc/guard-gart-vm-evidence.json';p.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps(out,indent=2));sys.exit(0 if not e else 1)
