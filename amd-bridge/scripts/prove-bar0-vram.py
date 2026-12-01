#!/usr/bin/env python3
import json,re,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
APP='/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge'
HDP_FLUSH=0x5480; HDP_INVALIDATE=0x2f30

def run(a):
 r=subprocess.run([APP,*a],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=5)
 if r.returncode: raise RuntimeError(r.stdout)
 return r.stdout
def val(out):
 m=re.search(r'(?:=|readback=)\s*0x([0-9a-fA-F]{8})',out)
 if not m: raise RuntimeError('bad output '+out)
 return int(m.group(1),16)
def readreg(x): return val(run(['readreg',hex(x)]))
def writereg(x,v): run(['writereg',hex(x),hex(v)])
def readbar0(x): return val(run(['readbar0',hex(x)]))
def writebar0(x,v): run(['writebar0',hex(x),hex(v)])
def flush(): writereg(HDP_FLUSH,1); readreg(HDP_FLUSH)
def invalidate(): writereg(HDP_INVALIDATE,1); readreg(HDP_INVALIDATE)
tests=[(0x2000,0x56170801),(0x100000,0x56170802),(0x08000000,0x56170803)]
ev={'created':datetime.now(timezone.utc).isoformat(),'script':Path(__file__).name,'tests':[]}
ok=True
try:
 for off,magic in tests:
  before=readbar0(off)
  writebar0(off,magic)
  immediate=readbar0(off)
  flush(); time.sleep(0.001); invalidate()
  final=readbar0(off)
  # Second read after a different aperture transaction, to reduce latch/noise risk.
  writebar0(off, magic ^ 0xffffffff)
  flush(); time.sleep(0.001); invalidate()
  inverted=readbar0(off)
  passed=(immediate==magic and final==magic and inverted==(magic^0xffffffff))
  ok &= passed
  ev['tests'].append({'offset':hex(off),'original':hex(before),'magic':hex(magic),'immediate':hex(immediate),'post_hdp':hex(final),'inverted':hex(inverted),'pass':passed})
 # Confirm initialized-memory gates are still present after aperture traffic.
 gates={
  'config_memsize_mb': readreg(0x5428)&0xffff,
  'mc_seq_misc0': readreg(0x2a00),
  'mc_vm_fb_location': readreg(0x2024),
  'bif_fb_en': readreg(0x5490),
  'blackout': readreg(0x20ac),
 }
 ev['post_gates']={k:hex(v) if not isinstance(v,int) or k=='config_memsize_mb' and v<4096 else v for k,v in gates.items()}
 ev['post_gates']={'config_memsize_mb':gates['config_memsize_mb'],'mc_seq_misc0':hex(gates['mc_seq_misc0']),'mc_vm_fb_location':hex(gates['mc_vm_fb_location']),'bif_fb_en':hex(gates['bif_fb_en']),'blackout':hex(gates['blackout'])}
 gates_ok=(gates['config_memsize_mb']>=128 and gates['mc_seq_misc0']&0x80 and gates['mc_vm_fb_location']&0xffff and (gates['bif_fb_en']&3)==3 and not(gates['blackout']&1))
 ev['result']='PASS_BAR0_VRAM_APERTURE' if ok and gates_ok else 'FAIL_BAR0_VRAM_APERTURE'
except Exception as e:
 ev['result']='ERROR_BAR0_VRAM_APERTURE';ev['error']=str(e)
p=(Path(__file__).resolve().parents[2] / 'evidence/gmc/bar0-vram-aperture-proof.json')
p.write_text(json.dumps(ev,indent=2)+'\n')
print(ev['result'],p)
for t in ev.get('tests',[]): print(' ',t)
sys.exit(0 if ev['result'].startswith('PASS') else 1)
