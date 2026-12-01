#!/usr/bin/env python3
"""Polaris gmc_v8 GPUVM/GART infrastructure proof.

Builds a VRAM-backed VMID0 page table, programs the gfx8 VM/TLB register
interface, writes one explicit PTE, and validates register/table readback.
This proves infrastructure state; end-to-end translation requires an engine.
"""
import json,re,struct,subprocess,sys,tempfile,time,os
from pathlib import Path
APP='/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge'
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'evidence/gmc/gart-vm-proof.json'
HDP_FLUSH=0x5480; HDP_INVALIDATE=0x2f30
# BAR5 indices
mmMC_VM_MX_L1_TLB_CNTL=0x819
mmVM_L2_CNTL=0x500; mmVM_L2_CNTL2=0x501; mmVM_L2_CNTL3=0x502; mmVM_L2_CNTL4=0x578
mmVM_CONTEXT0_PAGE_TABLE_START_ADDR=0x557; mmVM_CONTEXT0_PAGE_TABLE_END_ADDR=0x55f
mmVM_CONTEXT0_PAGE_TABLE_BASE_ADDR=0x54f; mmVM_CONTEXT8_PAGE_TABLE_BASE_ADDR=0x50e
mmVM_CONTEXT0_PROTECTION_FAULT_DEFAULT_ADDR=0x546
mmVM_CONTEXT0_CNTL2=0x50c; mmVM_CONTEXT0_CNTL=0x504
mmVM_CONTEXT1_PAGE_TABLE_START_ADDR=0x558; mmVM_CONTEXT1_PAGE_TABLE_END_ADDR=0x560
mmVM_CONTEXT1_PROTECTION_FAULT_DEFAULT_ADDR=0x547
mmVM_CONTEXT1_CNTL2=0x50d; mmVM_CONTEXT1_CNTL=0x505
mmVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR=0x575
mmVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR=0x576
mmVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET=0x577
mmVM_INVALIDATE_REQUEST=0x51e
mmCONFIG_MEMSIZE=0x150a; mmMC_VM_FB_LOCATION=0x809
mmMC_VM_AGP_TOP=0x80a; mmMC_VM_AGP_BOT=0x80b; mmMC_VM_AGP_BASE=0x80c
mmMC_VM_SYSTEM_APERTURE_LOW_ADDR=0x80d; mmMC_VM_SYSTEM_APERTURE_HIGH_ADDR=0x80e; mmMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR=0x80f

def b(idx):return idx*4
def run(args):
 r=subprocess.run([APP,*map(str,args)],text=True,capture_output=True,timeout=30)
 if r.returncode: raise RuntimeError(args[0]+' failed: '+r.stdout+r.stderr)
 return r.stdout
def readreg(idx):
 out=run(['readreg',hex(b(idx))]);return int(out.strip().split()[-1],16)
def write_plan(command,writes):
 fd,path=tempfile.mkstemp(prefix='vulcan-',suffix='.bin');os.close(fd)
 try:
  with open(path,'wb') as f:
   f.write(b'VSW1'+struct.pack('<I',len(writes)))
   for off,val in writes:f.write(struct.pack('<II',off,val&0xffffffff))
  t=time.time();out=run([command,path]);dt=time.time()-t
  return {'seconds':dt,'count':len(writes),'stdout':out.strip()}
 finally:
  try:os.unlink(path)
  except FileNotFoundError:pass
def writebar0(off,val):run(['writebar0',hex(off),hex(val)])
def readbar0(off):
 out=run(['readbar0',hex(off)]);return int(out.strip().split()[-1],16)
def hdp_flush():
 write_plan('streamregs',[(HDP_FLUSH,1)]);readreg(0x1520)

def main():
 ev={'schema':'vulcan.gart-vm-proof.v1','startedAt':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
 try:
  mem_mb=readreg(mmCONFIG_MEMSIZE)&0xffff
  fb_loc=readreg(mmMC_VM_FB_LOCATION)
  fb_base=(fb_loc&0xffff)<<24
  fb_top=(((fb_loc>>16)&0xffff)<<24)|0xffffff
  if not fb_base or fb_top<fb_base: raise RuntimeError(f'bad FB location {fb_loc:x}')
  vram_start=fb_base; vram_end=fb_top
  gart_start=0; gart_size=256*1024*1024; gart_end=gart_start+gart_size-1
  table_bar0_off=0x0f000000
  table_bytes=(gart_size//4096)*8
  table_mc=vram_start+table_bar0_off
  ev['layout']={'memSizeMiB':mem_mb,'fbLocation':hex(fb_loc),'vramStart':hex(vram_start),'vramEnd':hex(vram_end),'gartStart':hex(gart_start),'gartEnd':hex(gart_end),'gartSizeMiB':gart_size//1024//1024,'tableBar0Offset':hex(table_bar0_off),'tableMcAddress':hex(table_mc),'tableBytes':table_bytes,'tableEntries':table_bytes//8}
  # Zero the full 512 KiB VMID0 table through the proven BAR0 aperture.
  zero_writes=[(table_bar0_off+i*4,0) for i in range(table_bytes//4)]
  ev['tableZeroing']=write_plan('streambar0',zero_writes)
  hdp_flush()
  samples=[0,table_bytes//2,table_bytes-4]
  ev['tableZeroVerify']=[{'tableOffset':hex(x),'bar0Offset':hex(table_bar0_off+x),'actual':hex(readbar0(table_bar0_off+x)),'pass':readbar0(table_bar0_off+x)==0} for x in samples]
  # Write one explicit valid PTE: VA 0x100000 -> VRAM MC vram_start+0x200000.
  test_va=0x100000; target_mc=vram_start+0x200000
  pte=(target_mc&0x0000fffffffff000)|0x77
  pte_index=(test_va-gart_start)//4096; pte_off=pte_index*8
  pte_bar0=table_bar0_off+pte_off
  ev['testMapping']={'gpuVa':hex(test_va),'targetMc':hex(target_mc),'pte':hex(pte),'pteIndex':pte_index,'pteTableByteOffset':hex(pte_off)}
  ev['pteWrite']={'writes':[(hex(pte_bar0),hex(pte&0xffffffff)),(hex(pte_bar0+4),hex((pte>>32)&0xffffffff))]}
  writebar0(pte_bar0,pte&0xffffffff);writebar0(pte_bar0+4,(pte>>32)&0xffffffff);hdp_flush()
  lo=readbar0(pte_bar0);hi=readbar0(pte_bar0+4);actual=lo|(hi<<32)
  ev['testMapping'].update({'actualLow':hex(lo),'actualHigh':hex(hi),'actualPte':hex(actual),'pass':actual==pte})

  # Program system aperture and gfx8 VM/TLB state, matching gmc_v8_0_gart_enable.
  scratch=vram_start+0x400000
  regs=[]
  regs += [(mmMC_VM_SYSTEM_APERTURE_LOW_ADDR,vram_start>>12),(mmMC_VM_SYSTEM_APERTURE_HIGH_ADDR,vram_end>>12),(mmMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR,scratch>>12)]
  regs += [(mmMC_VM_AGP_BASE,0),(mmMC_VM_AGP_TOP,0x0fffffff),(mmMC_VM_AGP_BOT,0x0fffffff)]
  old_l1=readreg(mmMC_VM_MX_L1_TLB_CNTL)
  l1=(old_l1|0x1|0x2|0x40);l1=(l1&~0x18)|(3<<3);l1&=~0x20
  regs += [(mmMC_VM_MX_L1_TLB_CNTL,l1),(mmVM_L2_CNTL,0x30103),(mmVM_L2_CNTL2,0x30003),(mmVM_L2_CNTL3,0x24100003),(mmVM_L2_CNTL4,0)]
  regs += [(mmVM_CONTEXT0_PAGE_TABLE_START_ADDR,gart_start>>12),(mmVM_CONTEXT0_PAGE_TABLE_END_ADDR,gart_end>>12),(mmVM_CONTEXT0_PAGE_TABLE_BASE_ADDR,table_mc>>12),(mmVM_CONTEXT0_PROTECTION_FAULT_DEFAULT_ADDR,0),(mmVM_CONTEXT0_CNTL2,0),(mmVM_CONTEXT0_CNTL,0x11)]
  regs += [(mmVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR,0),(mmVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR,0),(mmVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET,0)]
  regs += [(mmVM_CONTEXT1_PAGE_TABLE_START_ADDR,0),(mmVM_CONTEXT1_PAGE_TABLE_END_ADDR,(1<<28)-1)]
  pte_base=table_mc>>12
  for i in range(1,16):
   regs.append(((mmVM_CONTEXT0_PAGE_TABLE_BASE_ADDR+i) if i<8 else (mmVM_CONTEXT8_PAGE_TABLE_BASE_ADDR+i-8),pte_base))
  regs += [(mmVM_CONTEXT1_PROTECTION_FAULT_DEFAULT_ADDR,0),(mmVM_CONTEXT1_CNTL2,4),(mmVM_CONTEXT1_CNTL,0x3000007),(mmVM_INVALIDATE_REQUEST,1)]
  ev['registerProgramming']=write_plan('streamregs',[(b(i),v) for i,v in regs])
  ev['registerProgramming']['l1Before']=hex(old_l1);ev['registerProgramming']['l1Programmed']=hex(l1)
  checks={x[0]:x[1] for x in regs}
  readbacks={}
  bad=[]
  for idx,want in checks.items():
   got=readreg(idx)
   write_effect_only=idx in (mmVM_L2_CNTL2,mmVM_INVALIDATE_REQUEST)
   passed=(got==want) or (write_effect_only and got==0) or (idx in (mmMC_VM_AGP_TOP,mmMC_VM_AGP_BOT) and got==(want&0x3ffff))
   readbacks[hex(idx)]={'expected':hex(want),'actual':hex(got),'pass':passed,'writeEffectOnly':write_effect_only}
   if not passed:bad.append(hex(idx))
  ev['registerVerify']={'pass':not bad,'bad':bad,'readbacks':readbacks}
  gates=all(x['pass'] for x in ev['tableZeroVerify']) and ev['testMapping']['pass'] and not bad
  ev['analysis']={'infrastructureReady':gates,'endToEndTranslationProven':False,'note':'No CP/SDMA engine is active yet; this proof validates page-table storage and VM/TLB register state, not translated DMA.'}
  ev['result']='PASS_GART_VM_INFRASTRUCTURE' if gates else 'FAIL_GART_VM_INFRASTRUCTURE'
  rc=0 if gates else 2
 except Exception as e:
  ev['result']='ERROR_GART_VM_INFRASTRUCTURE';ev['error']=str(e);rc=1
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(ev,indent=2,sort_keys=True)+'\n')
 print(json.dumps({'result':ev['result'],'output':str(OUT),'layout':ev.get('layout'),'analysis':ev.get('analysis'),'error':ev.get('error')},indent=2))
 return rc
if __name__=='__main__':sys.exit(main())
