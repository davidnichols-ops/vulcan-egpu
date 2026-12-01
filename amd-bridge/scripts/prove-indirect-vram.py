#!/usr/bin/env python3
import json,re,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
APP='/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge'
MM_INDEX=0x0; MM_DATA=0x4; MM_INDEX_HI=0x18
HDP_FLUSH=0x5480; HDP_INVALIDATE=0x2f30

def run(a):
 r=subprocess.run([APP,*a],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=5)
 return r.returncode,r.stdout
def read(off):
 rc,o=run(['readreg',hex(off)])
 if rc: raise RuntimeError(o)
 return int(re.search(r'=\s*0x([0-9a-fA-F]{8})',o).group(1),16)
def write(off,val):
 rc,o=run(['writereg',hex(off),hex(val)])
 if rc: raise RuntimeError(o)
def indirect_read(pos):
 write(MM_INDEX,(pos&0x7fffffff)|0x80000000); write(MM_INDEX_HI,pos>>31); return read(MM_DATA)
def indirect_write(pos,val):
 write(MM_INDEX,(pos&0x7fffffff)|0x80000000); write(MM_INDEX_HI,pos>>31); write(MM_DATA,val)
def flush(): write(HDP_FLUSH,1); read(HDP_FLUSH)
def invalidate(): write(HDP_INVALIDATE,1); read(HDP_INVALIDATE)
pos=0x2000; magic=0x5617c0de
ev={'created':datetime.now(timezone.utc).isoformat(),'pos':pos,'magic':hex(magic)}
try:
 orig=indirect_read(pos); ev['original']=hex(orig)
 indirect_write(pos,magic); flush(); time.sleep(0.001); invalidate(); got=indirect_read(pos)
 ev['readback']=hex(got); ev['restored']='not-restored-uninitialized-memory'
 ev['result']='PASS_INDIRECT_VRAM' if got==magic else 'FAIL_INDIRECT_VRAM'
except Exception as e:
 ev['result']='ERROR_INDIRECT_VRAM'; ev['error']=str(e)
p=(Path(__file__).resolve().parents[2] / 'evidence/gmc/indirect-vram-proof.json')
p.write_text(json.dumps(ev,indent=2)+'\n')
print(ev['result'],p,ev)
sys.exit(0 if ev['result'].startswith('PASS') else 1)
