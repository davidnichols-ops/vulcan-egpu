#!/usr/bin/env python3
"""Replay the reconstructed explicit Polaris10 MC init register sequence.

This is not an ATOM bytecode interpreter. It replays a fixed register/write
sequence reconstructed offline from this card's VBIOS data flow, with explicit
settle/poll gates and before/after evidence.
"""
from __future__ import annotations
import argparse,json,re,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path

APP='/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge'
SEQ=(Path(__file__).resolve().parents[2] / 'amd-bridge/data/polaris10-mc-init-sequence.json')
OUT=(Path(__file__).resolve().parents[2] / 'evidence/gmc')
REGS={
 'mc_seq_misc0':0x2a00,'mc_seq_sup_cntl':0x28c8,'mc_seq_status_m':0x29f4,
 'mc_seq_misc9':0x2b9c,'config_memsize':0x5428,'mc_vm_fb_location':0x2024,
 'mc_config_mcd':0x20a0,'mc_shared_blackout_cntl':0x20ac,'bif_fb_en':0x5490,
 'mc_arb_ramcfg':0x2760,'mc_shared_chmap':0x2004,'grbm_status':0x8010,
 'grbm_status2':0x8008,'srbm_status':0xe50,'bios_scratch_7':0x1740,
 'mc_io_debug_up13':0x2a48,
}

def run(args):
 r=subprocess.run([APP,*args],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=5)
 return r.returncode,r.stdout

def read(off):
 rc,out=run(['readreg',hex(off)])
 if rc: raise RuntimeError(f'read {off:#x} failed: {out}')
 m=re.search(r'=\s*0x([0-9a-fA-F]{8})',out)
 if not m: raise RuntimeError(f'bad read output: {out}')
 return int(m.group(1),16)

def write(off,val):
 rc,out=run(['writereg',hex(off),hex(val)])
 if rc: raise RuntimeError(f'write {off:#x}={val:#x} failed: {out}')

def state():
 return {k:read(v) for k,v in REGS.items()}

def hx(s): return {k:hex(v) for k,v in s.items()}

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--dry-run',action='store_true')
 ap.add_argument('--timeout-s',type=float,default=5.0)
 args=ap.parse_args()
 data=json.loads(SEQ.read_text()); writes=data['writes']
 pre=state()
 ev={'created':datetime.now(timezone.utc).isoformat(),'script':Path(__file__).name,
     'sequence':str(SEQ),'sequence_sha_source':data.get('source_sha256'),
     'write_count':len(writes),'pre':hx(pre),'result':'DRY_RUN' if args.dry_run else 'INCOMPLETE'}
 if args.dry_run:
  path=OUT/'mc-sequence-dry-run.json'; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(ev,indent=2)+'\n')
  print('MC_SEQUENCE_DRY_RUN',len(writes),path); return 0
 start=time.monotonic(); errors=[]; written=0
 try:
  for ent in writes:
   write(ent['byte_offset'],ent['value']); written+=1
   # Coarse reconstruction of ATOM settle loops. MMIO readback in writereg is
   # already a PCI ordering fence; these waits cover sequencer/PHY latency.
   if ent['n'] in {671,689,764,770,772,827}: time.sleep(0.010)
   elif ent['n'] in {835,836,845,846,855,856,865,866,929,930,939,940,949,950,959,960}: time.sleep(0.002)
 except Exception as e:
  errors.append(str(e))
 stream=time.monotonic()-start
 # Poll training and memory-size gates explicitly after the fixed sequence.
 deadline=time.monotonic()+args.timeout_s; polls=0
 while time.monotonic()<deadline:
  polls+=1
  try:
   cur=state()
   if (cur['mc_seq_misc0']&0x80) and (cur['config_memsize']&0xffff)>=128 and (cur['mc_vm_fb_location']&0xffff)!=0:
    break
  except Exception as e:
   errors.append(str(e)); break
  time.sleep(0.01)
 post=state()
 mem=post['config_memsize']&0xffff; fb=post['mc_vm_fb_location']; misc=post['mc_seq_misc0']
 gates={
  'trained_bit':bool(misc&0x80),'memsize_mb':mem,'memsize_valid':mem>=128,
  'fb_location':hex(fb),'fb_base_nonzero':bool(fb&0xffff),
  'bif_fb_enabled':(post['bif_fb_en']&3)==3,'blackout_clear':(post['mc_shared_blackout_cntl']&1)==0,
 }
 result='PASS_MC_SEQUENCE' if not errors and all([gates['trained_bit'],gates['memsize_valid'],gates['fb_base_nonzero'],gates['bif_fb_enabled'],gates['blackout_clear']]) else 'FAIL_MC_SEQUENCE'
 ev.update({'stream_seconds':stream,'writes_completed':written,'errors':errors,'post':hx(post),'gates':gates,'polls':polls,'result':result})
 path=OUT/'mc-init-sequence-replay.json'; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(ev,indent=2)+'\n')
 print(f'{result} evidence={path}')
 print(' gates',gates)
 return 0 if result.startswith('PASS') else 1
if __name__=='__main__': sys.exit(main())
