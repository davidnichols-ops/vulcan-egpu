#!/usr/bin/env python3
"""Stage Polaris IP firmware in VRAM and request SMC LoadUcodes."""
import argparse,importlib.util,json,struct,sys,tempfile,time,os,subprocess
from pathlib import Path
spec=importlib.util.spec_from_file_location('smc',str(Path(__file__).resolve().parents[2] / 'amd-bridge/scripts/probe-smc-start.py'))
smc=importlib.util.module_from_spec(spec);spec.loader.exec_module(smc)
ROOT=Path(__file__).resolve().parents[2];FW=ROOT/'amd-bridge/firmware/amdgpu';OUT=ROOT/'evidence/firmware/load-ucodes-proof.json'
APP='/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge'
IDS={'sdma0':(1,0x2),'sdma1':(2,0x4),'ce':(3,0x8),'pfp':(4,0x10),'me':(5,0x20),'mec':(6,0x40),'jt1':(7,0x80),'jt2':(8,0x100),'rlc':(10,0x400)}
FULL=0x2|0x4|0x8|0x10|0x20|0x40|0x80|0x100|0x400
RLC=0x400

def run(args,timeout=30):
 r=subprocess.run([APP,*map(str,args)],text=True,capture_output=True,timeout=timeout)
 if r.returncode:raise RuntimeError(args[0]+' failed '+r.stdout+r.stderr)
 return r.stdout
def readbar0(off):return int(run(['readbar0',hex(off)]).strip().split()[-1],16)
def plan(path,writes):
 with open(path,'wb') as f:
  f.write(b'VSW1'+struct.pack('<I',len(writes)))
  for o,v in writes:f.write(struct.pack('<II',o,v&0xffffffff))
def streambar0(writes,timeout=60):
 fd,path=tempfile.mkstemp(prefix='vulcan-fw-',suffix='.bin');os.close(fd)
 try:
  plan(path,writes);t=time.time();out=run(['streambar0',path],timeout);return {'seconds':time.time()-t,'count':len(writes),'stdout':out.strip()}
 finally:
  try:os.unlink(path)
  except FileNotFoundError:pass
def hdp():smc.write_many([(0x5480,1)])
def le32(b,o):return struct.unpack_from('<I',b,o)[0]
def common(blob):return le32(blob,0x18),le32(blob,0x14),le32(blob,0x10)&0xffff
def roundup(x,a):return (x+a-1)//a*a
def pack_entry(uid,ver,addr,sz,flags):return struct.pack('<HHIIIIIHH',uid,ver,(addr>>32)&0xffffffff,addr&0xffffffff,0,0,sz,flags,0)
def build(fwmask):
 entries=[];blobs=[];off=0
 def place(image):
  nonlocal off
  aligned=roundup(off,4096);start=aligned;off=aligned+roundup(len(image),4096);return start,image
 def add_common(name,key,flags=0):
  uid,mask=IDS[key]
  if not (fwmask&mask):return
  blob=(FW/name).read_bytes();uo,us,ver=common(blob);image=blob[uo:uo+us];start,img=place(image);addr=fw_gpu_base+start
  blobs.append({'name':name,'offset':start,'image':img,'expectedFirst':le32(img,0),'expectedLast':le32(img,len(img)-4),'addr':addr})
  entries.append((uid,ver,addr,len(image),flags,key))
 # order follows Linux/reference
 add_common('polaris10_rlc.bin','rlc',1)
 add_common('polaris10_ce.bin','ce')
 add_common('polaris10_pfp.bin','pfp')
 add_common('polaris10_me.bin','me')
 if fwmask&IDS['mec'][1]:
  blob=(FW/'polaris10_mec.bin').read_bytes();uo,us,ver=common(blob);jt_off=le32(blob,36);jt_sz=le32(blob,40);mec_bytes=jt_off*4;jt_bytes=jt_sz*4
  image=blob[uo:uo+mec_bytes];start,img=place(image);addr=fw_gpu_base+start;blobs.append({'name':'polaris10_mec.bin-main','offset':start,'image':img,'expectedFirst':le32(img,0),'expectedLast':le32(img,len(img)-4),'addr':addr});entries.append((IDS['mec'][0],ver,addr,len(image),1,'mec'))
  if fwmask&IDS['jt1'][1]:
   image=blob[uo+mec_bytes:uo+mec_bytes+jt_bytes];start,img=place(image);addr=fw_gpu_base+start;blobs.append({'name':'polaris10_mec.bin-jt','offset':start,'image':img,'expectedFirst':le32(img,0),'expectedLast':le32(img,len(img)-4),'addr':addr});entries.append((IDS['jt1'][0],ver,addr,len(image),0,'jt1'));entries.append((IDS['jt2'][0],ver,addr,len(image),0,'jt2'))
 add_common('polaris10_sdma.bin','sdma0')
 add_common('polaris10_sdma1.bin','sdma1')
 toc=struct.pack('<II',1,len(entries))+b''.join(pack_entry(*e[:5]) for e in entries)
 return entries,blobs,toc
# VRAM layout in visible BAR0 window, away from GART table at 0x0f000000.
smu_off=0x1000000;hdr_off=0x1100000;fw_off=0x1200000;smu_size=200*4096
vram_start=0xf400000000
smu_gpu=vram_start+smu_off;hdr_gpu=vram_start+hdr_off;fw_gpu_base=vram_start+fw_off

def dwords(data):return [le32(data,i) for i in range(0,len(data)//4*4,4)]
def writes_for(off,data):return [(off+i*4,v) for i,v in enumerate(dwords(data))]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mask',default=hex(FULL));ap.add_argument('--stop-after-staging',action='store_true');args=ap.parse_args()
 fwmask=int(args.mask,0);ev={'schema':'vulcan.load-ucodes-proof.v1','startedAt':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'fwMask':hex(fwmask)}
 try:
  pre=smc.snapshot();ev['preSmc']=smc.hxmap(pre)
  if not smc.smc_running(pre):raise RuntimeError('SMC is not running')
  entries,blobs,toc=build(fwmask)
  ev['layout']={'smuOff':hex(smu_off),'smuGpu':hex(smu_gpu),'hdrOff':hex(hdr_off),'hdrGpu':hex(hdr_gpu),'fwOff':hex(fw_off),'fwGpuBase':hex(fw_gpu_base),'entries':[{'id':x[0],'mask':hex(IDS[x[5]][1]),'version':hex(x[1]),'address':hex(x[2]),'size':x[3],'flags':x[4],'name':x[5]} for x in entries]}
  ev['zeroSmuDram']=streambar0([(smu_off+i*4,0) for i in range(smu_size//4)])
  hdp()
  writes=[]
  for b in blobs:writes.extend(writes_for(fw_off+b['offset'],b['image']))
  ev['firmwareStaging']=streambar0(writes);hdp()
  ver=[];ok=True
  for b in blobs:
   base=fw_off+b['offset'];lastoff=base+len(b['image'])-4;first=readbar0(base);last=readbar0(lastoff);good=(first==b['expectedFirst'] and last==b['expectedLast']);ok&=good;ver.append({'name':b['name'],'first':hex(first),'firstExpected':hex(b['expectedFirst']),'last':hex(last),'lastExpected':hex(b['expectedLast']),'pass':good})
  ev['stagingVerify']={'pass':ok,'images':ver}
  if not ok:raise RuntimeError('firmware image staging readback mismatch')
  ev['tocWrite']=streambar0(writes_for(hdr_off,toc));hdp()
  # process firmware header SoftRegisters pointer, then clear UcodeLoadStatus
  soft=smc.smc_read(0x20000+48);ev['softRegistersStart']=hex(soft)
  if soft in (0,0xffffffff):raise RuntimeError(f'invalid soft registers start {soft:x}')
  smc.smc_write(soft+0x6c,0);ev['ucodeLoadStatusCleared']=hex(smc.smc_read(soft+0x6c))
  if args.stop_after_staging:
   ev['result']='PASS_STOP_AFTER_STAGING';rc=0
  else:
   msgs=[]
   for msg,arg,label in [(0x252,smu_gpu>>32,'SMU_DRAM_HI'),(0x253,smu_gpu&0xffffffff,'SMU_DRAM_LO'),(0x250,hdr_gpu>>32,'DRV_DRAM_HI'),(0x251,hdr_gpu&0xffffffff,'DRV_DRAM_LO'),(0x254,fwmask,'LoadUcodes')]:
    r=smc.send_msg(msg,arg,10);r['label']=label;msgs.append(r)
    if not r['pass']:raise RuntimeError(f'{label} failed '+json.dumps(r))
   ev['messages']=msgs
   deadline=time.time()+20;status=0;polls=0
   while time.time()<deadline:
    polls+=1;status=smc.smc_read(soft+0x6c)
    if (status&fwmask)==fwmask:break
    time.sleep(0.02)
   ev['ucodeLoad']={'status':hex(status),'mask':hex(fwmask),'pass':(status&fwmask)==fwmask,'polls':polls,'seconds':20-max(0,deadline-time.time())}
   ev['postSmc']=smc.hxmap(smc.snapshot())
   if not ev['ucodeLoad']['pass']:raise RuntimeError(f'UcodeLoadStatus timeout status={status:x} want={fwmask:x}')
   ev['result']='PASS_LOAD_UCODES';rc=0
 except Exception as e:
  ev['result']='FAIL_LOAD_UCODES';ev['error']=str(e)
  try:ev['failureSmc']=smc.hxmap(smc.snapshot())
  except Exception:pass
  rc=1
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(ev,indent=2,sort_keys=True)+'\n')
 print(json.dumps({'result':ev['result'],'output':str(OUT),'layout':ev.get('layout'),'ucodeLoad':ev.get('ucodeLoad'),'error':ev.get('error')},indent=2));return rc
if __name__=='__main__':sys.exit(main())
