#!/usr/bin/env python3
"""Run the hardware ATOM ASIC_Init proof and validate MC/BAR0 persistence."""
import json,struct,subprocess,tempfile,os,time
from pathlib import Path
from datetime import datetime,timezone
H='/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge'
ROOT=Path(__file__).resolve().parents[2]
ATOM=ROOT/'amd-bridge/tools/atom-hw'
BIOS=Path(os.environ.get('ATOM_BIOS', str(ROOT/'amd-bridge/vbios-live.bin')))
OUTD=ROOT/'evidence/atom';OUTD.mkdir(parents=True,exist_ok=True)
LOG=OUTD/'asic-init-hw-log.jsonl';STDOUT=OUTD/'asic-init-hw-stdout.txt';PROOF=OUTD/'atom-asic-init-proof.json'

def run(args,timeout=30,check=True):
 r=subprocess.run([str(x) for x in args],text=True,capture_output=True,timeout=timeout)
 if check and r.returncode:raise RuntimeError(f'{args}: {r.stdout} {r.stderr}')
 return r

def rr(x):return int(run([H,'readreg',hex(x)]).stdout.split()[-1],16)
def wr(x,v):run([H,'writereg',hex(x),hex(v)])
def rb(x):return int(run([H,'readbar0',hex(x)]).stdout.split()[-1],16)
def state():return {k:rr(v) for k,v in {'misc0':0x2a00,'statusM':0x29f4,'trainWakeup':0x28e8,'supCntl':0x28c8,'memsize':0x5428,'fbLoc':0x2024,'bifFb':0x5490}.items()}
def scan(base=0x1800000,n=1024):
 vals=[0x71000000+i for i in range(n)]
 fd,path=tempfile.mkstemp();os.close(fd)
 with open(path,'wb') as f:
  f.write(b'VSW1'+struct.pack('<I',n))
  for i,v in enumerate(vals):f.write(struct.pack('<II',base+i*4,v))
 run([H,'streambar0',path],timeout=20);os.unlink(path)
 wr(0x5480,1);rr(0x5480);wr(0x2f30,1);rr(0x2f30)
 bad=[]
 for i,v in enumerate(vals):
  got=rb(base+i*4)
  if got!=v:bad.append({'offset':hex(i*4),'expected':hex(v),'got':hex(got)})
 return {'base':hex(base),'dwords':n,'badCount':len(bad),'firstBad':bad[:16]}

ev={'schema':'vulcan.atom-asic-init-proof.v1','created':datetime.now(timezone.utc).isoformat(),'result':'INCOMPLETE'}
try:
 run([H,'writeconfig16','0x4','0x6'])
 ev['pre']=state()
 LOG.unlink(missing_ok=True)
 with STDOUT.open('w') as so:
  r=subprocess.run([str(ATOM),str(BIOS),str(LOG),'0'],stdout=so,stderr=subprocess.STDOUT,text=True,timeout=180)
 ev['atomReturnCode']=r.returncode
 ev['postAtom']=state()
 gates={
  'atomCompleted':r.returncode==0,
  'trainedBit':bool(ev['postAtom']['misc0']&0x80),
  'trainDoneD0D1':(ev['postAtom']['trainWakeup']&0xc0000000)==0xc0000000,
  'memsizeMb':ev['postAtom']['memsize']&0xffff,
 }
 if r.returncode==0:
  # Apply Linux HDP aperture finalization after bytecode init.
  # Keep this narrow: BIF framebuffer enable plus HDP flush/invalidate.
  wr(0x5490,rr(0x5490)|3)
  ev['scan']=scan()
  ev['postScan']=state()
  gates['scanClean']=ev['scan']['badCount']==0
 else:
  gates['scanClean']=False
  ev['scanSkipped']='ATOM execution failed; avoiding additional BAR0 traffic in an unknown hardware state'
 ev['gates']=gates
 ev['result']='PASS_ATOM_ASIC_INIT' if gates['atomCompleted'] and gates['scanClean'] and gates['memsizeMb']>=128 else 'FAIL_ATOM_ASIC_INIT'
except Exception as e:
 ev['result']='FAIL_ATOM_ASIC_INIT';ev['error']=str(e)
 try:ev['failureState']=state()
 except Exception:pass
PROOF.write_text(json.dumps(ev,indent=2,sort_keys=True)+'\n')
print(json.dumps({'result':ev['result'],'proof':str(PROOF),'gates':ev.get('gates'),'error':ev.get('error')},indent=2))
raise SystemExit(0 if ev['result'].startswith('PASS') else 1)
