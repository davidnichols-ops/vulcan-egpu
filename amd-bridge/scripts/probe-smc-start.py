#!/usr/bin/env python3
"""Staged Polaris10 SMC firmware load/start proof through VulcanAMDBridge.

This does not execute ATOM. It follows the Linux SMU7 protected/non-protected
SMC start sequences using direct BAR5 writes plus the SMC indirect port.
"""
import argparse, hashlib, json, os, struct, subprocess, sys, tempfile, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HOST=Path('/Applications/VulcanAMDBridge.app/Contents/MacOS/VulcanAMDBridge')
OUTDIR=ROOT/'evidence'/'smc'
FWDIR=ROOT/'amd-bridge'/'firmware'/'amdgpu'

# direct BAR5 register byte offsets (register index * 4)
mmSMC_IND_ACCESS_CNTL=0x92*4
mmSMC_MESSAGE_0=0x94*4
mmSMC_RESP_0=0x95*4
mmSMC_MSG_ARG_0=0xa4*4
mmSMC_IND_INDEX_11=0x1ac*4
mmSMC_IND_DATA_11=0x1ad*4

# SMC indirect register indices
ixSMC_PC_C=0x80000370
ixFIRMWARE_FLAGS=0x3f000
ixRCU_UC_EVENTS=0xc0000004
ixSMU_STATUS=0xe0003088
ixSMU_FIRMWARE=0xe00030a4
SMC_SYSCON_RESET_CNTL=0x80000000
SMC_SYSCON_CLOCK_CNTL_0=0x80000004

BOOT_SEQ_DONE=0x80
INTERRUPTS_ENABLED=0x1
RCU_INTERRUPTS_ENABLED=0x10000
SMU_DONE=0x1
SMU_PASS=0x2
PPSMC_MSG_Test=0x100

def run_host(*args, check=True):
    p=subprocess.run([str(HOST),*map(str,args)],text=True,capture_output=True)
    if check and p.returncode:
        raise RuntimeError(f"host {' '.join(map(str,args))} failed rc={p.returncode}: {p.stdout}{p.stderr}")
    return p

def readreg(off):
    p=run_host('readreg',hex(off))
    # BAR5 [0x0248] = 0x00000000
    return int(p.stdout.strip().split()[-1],16)

def plan_write(path,writes):
    with open(path,'wb') as f:
        f.write(b'VSW1'+struct.pack('<I',len(writes)))
        for off,val in writes: f.write(struct.pack('<II',off,val&0xffffffff))

def stream_writes(writes,label='stream'):
    fd,path=tempfile.mkstemp(prefix='vulcan-smc-',suffix='.bin',dir='/tmp')
    os.close(fd)
    try:
        plan_write(path,writes)
        t=time.time(); p=run_host('streamregs',path); dt=time.time()-t
        return {'seconds':dt,'stdout':p.stdout.strip(),'count':len(writes),'label':label}
    finally:
        try: os.unlink(path)
        except FileNotFoundError: pass

def write_many(writes):
    return stream_writes(writes,'control')

def smc_read(ind):
    write_many([(mmSMC_IND_INDEX_11,ind)])
    return readreg(mmSMC_IND_DATA_11)

def smc_write(ind,val):
    return write_many([(mmSMC_IND_INDEX_11,ind),(mmSMC_IND_DATA_11,val)])

def snapshot():
    keys={
      'ixSMC_PC_C':ixSMC_PC_C,'ixFIRMWARE_FLAGS':ixFIRMWARE_FLAGS,
      'ixRCU_UC_EVENTS':ixRCU_UC_EVENTS,'ixSMU_STATUS':ixSMU_STATUS,
      'ixSMU_FIRMWARE':ixSMU_FIRMWARE,'SMC_SYSCON_RESET_CNTL':SMC_SYSCON_RESET_CNTL,
      'SMC_SYSCON_CLOCK_CNTL_0':SMC_SYSCON_CLOCK_CNTL_0,
    }
    d={k:smc_read(v) for k,v in keys.items()}
    d.update({
      'mmSMC_IND_ACCESS_CNTL':readreg(mmSMC_IND_ACCESS_CNTL),
      'mmSMC_RESP_0':readreg(mmSMC_RESP_0),
      'mmSMC_MESSAGE_0':readreg(mmSMC_MESSAGE_0),
      'mmSMC_MSG_ARG_0':readreg(mmSMC_MSG_ARG_0),
    })
    return d

def hxmap(d): return {k:hex(v) for k,v in d.items()}

def wait_for(name,fn,timeout=5.0,interval=0.01):
    t0=time.time(); last=None; polls=0
    while time.time()-t0 < timeout:
        last=fn(); polls+=1
        if last[0]:
            return {'pass':True,'name':name,'seconds':time.time()-t0,'polls':polls,'last':hex(last[1])}
        time.sleep(interval)
    return {'pass':False,'name':name,'seconds':time.time()-t0,'polls':polls,'last':hex(last[1] if last else 0)}

def parse_fw(path):
    blob=path.read_bytes()
    ucode_off=struct.unpack_from('<I',blob,0x18)[0]
    ucode_size=struct.unpack_from('<I',blob,0x14)[0]
    if ucode_off+ucode_size > len(blob) or ucode_size%4:
        raise RuntimeError(f'bad common firmware layout off={ucode_off:x} size={ucode_size:x} file={len(blob):x}')
    image=blob[ucode_off:ucode_off+ucode_size]
    return blob,image,{'file':str(path),'fileSize':len(blob),'ucodeOffset':ucode_off,'ucodeSize':ucode_size,'sha256':hashlib.sha256(blob).hexdigest(),'imageSha256':hashlib.sha256(image).hexdigest()}

def upload_image(image,evidence):
    acc0=readreg(mmSMC_IND_ACCESS_CNTL)
    # Do not use AUTO_INCREMENT here: the current DEXT write primitive performs
    # a readback after every write. If the data-port read also advances the SMC
    # indirect address, auto-increment skips/corrupts dwords. Per-address writes
    # are still fast through streamregs and are exactly ordered.
    writes=[]
    for i in range(0,len(image),4):
        val=struct.unpack_from('<I',image,i)[0]
        writes.append((mmSMC_IND_INDEX_11,0x20000+i))
        writes.append((mmSMC_IND_DATA_11,val))
    writes.append((mmSMC_IND_ACCESS_CNTL,acc0&~0x800))
    t=time.time(); r=stream_writes(writes,'smc-fw-upload-per-address'); dt=time.time()-t
    evidence['upload']={**r,'totalSeconds':dt,'accessBefore':hex(acc0),'dwords':len(image)//4,'mode':'per-address-no-auto-increment'}
    # verify sparse samples while still reset
    samples=sorted(set([0,4,8,12,len(image)//2 & ~3,len(image)-16,len(image)-4]))
    ver=[]
    ok=True
    for rel in samples:
        got=smc_read(0x20000+rel)
        want=struct.unpack_from('<I',image,rel)[0]
        ver.append({'offset':hex(rel),'smcAddress':hex(0x20000+rel),'expected':hex(want),'actual':hex(got),'match':got==want})
        ok &= got==want
    evidence['uploadVerify']={'pass':ok,'samples':ver}
    if not ok: raise RuntimeError('SMC firmware sparse readback verification failed')

def send_msg(msg,arg=None,timeout=10.0):
    t0=time.time()
    # wait for prior response state, then clear it
    while time.time()-t0<timeout:
        resp=readreg(mmSMC_RESP_0)&0xffff
        if resp not in (0,0xffff): break
        time.sleep(0.005)
    pre=readreg(mmSMC_RESP_0)&0xffff
    writes=[]
    if pre not in (0,0xffff): writes.append((mmSMC_RESP_0,0))
    if arg is not None: writes.append((mmSMC_MSG_ARG_0,arg))
    writes.append((mmSMC_MESSAGE_0,msg))
    write_many(writes)
    t1=time.time(); final=0
    while time.time()-t1<timeout:
        final=readreg(mmSMC_RESP_0)&0xffff
        if final not in (0,0xffff): break
        time.sleep(0.005)
    return {'message':hex(msg),'argument':hex(arg or 0),'preResponse':hex(pre),'response':hex(final),'seconds':time.time()-t0,'pass':final==1}

def smc_running(s):
    pc=s['ixSMC_PC_C']; clk=s['SMC_SYSCON_CLOCK_CNTL_0']
    return (pc not in (0,0xffffffff,0xaaaa5555,0x5555aaaa) and 0x20100 <= pc < 0xffffff00 and (clk&1)==0)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--probe-only',action='store_true')
    ap.add_argument('--phase2-only',action='store_true',help='continue after an already successful protected-mode test without re-uploading')
    ap.add_argument('--stop-after',choices=['upload','test','phase2'],default='phase2')
    ap.add_argument('--skip-upload-verify',action='store_true')
    ap.add_argument('--output',default=str(OUTDIR/'smc-start-proof.json'))
    args=ap.parse_args()
    OUTDIR.mkdir(parents=True,exist_ok=True)
    ev={'schema':'vulcan.smc-start-proof.v1','startedAt':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'host':str(HOST)}
    try:
        ev['pre']=hxmap(snapshot())
        fwreg=smc_read(ixSMU_FIRMWARE)
        protected=bool((fwreg>>16)&1)
        sel=bool((fwreg>>17)&1)
        fwname='polaris10_smc.bin' if sel else 'polaris10_smc_sk.bin'
        ev['mode']={'smuFirmware':hex(fwreg),'protectedMode':protected,'smuSel':sel,'firmware':fwname,'preRunning':smc_running({k:int(v,16) for k,v in ev['pre'].items() if k in ('ixSMC_PC_C','SMC_SYSCON_CLOCK_CNTL_0')})}
        if args.probe_only:
            ev['result']='PASS_PROBE_ONLY'
            return 0
        if args.phase2_only:
            pre=snapshot(); ev['checkpoints']=[{'name':'phase2-entry','registers':hxmap(pre)}]
            if (pre['ixSMU_STATUS']&SMU_PASS)==0:
                raise RuntimeError(f'phase2-only requires prior SMU_PASS status, got {pre["ixSMU_STATUS"]:x}')
            smc_write(ixFIRMWARE_FLAGS,0)
            rst=smc_read(SMC_SYSCON_RESET_CNTL); smc_write(SMC_SYSCON_RESET_CNTL,rst|1)
            mid=smc_read(SMC_SYSCON_RESET_CNTL); smc_write(SMC_SYSCON_RESET_CNTL,mid&~1)
            ev['actions']=[{'action':'protection-phase2-reset-toggle','resetEntry':hex(rst),'resetAsserted':hex(mid),'resetAfter':hex(smc_read(SMC_SYSCON_RESET_CNTL))}]
            w=wait_for('firmware_interrupts_enabled',lambda:((smc_read(ixFIRMWARE_FLAGS)&INTERRUPTS_ENABLED)!=0,smc_read(ixFIRMWARE_FLAGS)),20)
            ev['waits']=[w]
            ev['post']=hxmap(snapshot())
            postraw={k:int(v,16) for k,v in ev['post'].items()}
            ev['analysis']={'smcRunning':smc_running(postraw),'firmwareInterruptsEnabled':bool(postraw['ixFIRMWARE_FLAGS']&INTERRUPTS_ENABLED),'pc':hex(postraw['ixSMC_PC_C'])}
            if not w['pass'] and not ev['analysis']['smcRunning']:
                raise RuntimeError('SMC firmware phase2 initialization timeout')
            ev['result']='PASS_SMC_STARTED' if (w['pass'] or ev['analysis']['smcRunning']) else 'FAIL_SMC_NOT_STARTED'
            return 0 if ev['result'].startswith('PASS') else 2

        blob,image,info=parse_fw(FWDIR/fwname); ev['firmware']=info

        # protected and non-protected flows both start by asserting reset and uploading.
        s0=snapshot(); ev['checkpoints']=[{'name':'initial','registers':hxmap(s0)}]
        if not protected:
            w=wait_for('boot_seq_done',lambda:((smc_read(ixRCU_UC_EVENTS)&BOOT_SEQ_DONE)!=0,smc_read(ixRCU_UC_EVENTS)),30)
            ev.setdefault('waits',[]).append(w)
            if not w['pass']: raise RuntimeError('boot_seq_done timeout before non-protected SMC upload')
            smc_write(ixFIRMWARE_FLAGS,0)
        # assert reset
        rst=smc_read(SMC_SYSCON_RESET_CNTL); smc_write(SMC_SYSCON_RESET_CNTL,rst|1)
        ev.setdefault('actions',[]).append({'action':'assert-reset','before':hex(rst),'after':hex(smc_read(SMC_SYSCON_RESET_CNTL))})
        ev['checkpoints'].append({'name':'reset-asserted','registers':hxmap(snapshot())})

        upload_image(image,ev)
        ev['checkpoints'].append({'name':'firmware-uploaded','registers':hxmap(snapshot())})
        if args.stop_after=='upload':
            ev['result']='PASS_STOP_AFTER_UPLOAD'
            return 0

        if protected:
            smc_write(ixSMU_STATUS,0)
            ev['actions'].append({'action':'clear-smu-status','after':hex(smc_read(ixSMU_STATUS))})
        else:
            # jump opcode at SRAM address zero for non-protected mode
            b=bytes([0xe0,0x00,0x80,0x40]); val=(b[0]<<24)|(b[1]<<16)|(b[2]<<8)|b[3]
            smc_write(ixSMC_PC_C*0+0x0,val)  # direct SMC SRAM address zero through indirect port
            ev['actions'].append({'action':'program-jump-on-start','value':hex(val)})

        clk=smc_read(SMC_SYSCON_CLOCK_CNTL_0); smc_write(SMC_SYSCON_CLOCK_CNTL_0,clk&~1)
        rst=smc_read(SMC_SYSCON_RESET_CNTL); smc_write(SMC_SYSCON_RESET_CNTL,rst&~1)
        ev['actions'].append({'action':'enable-clock-deassert-reset','clockBefore':hex(clk),'clockAfter':hex(smc_read(SMC_SYSCON_CLOCK_CNTL_0)),'resetBefore':hex(rst),'resetAfter':hex(smc_read(SMC_SYSCON_RESET_CNTL))})
        ev['checkpoints'].append({'name':'released','registers':hxmap(snapshot())})

        if protected:
            w=wait_for('rcu_interrupts_enabled',lambda:((smc_read(ixRCU_UC_EVENTS)&RCU_INTERRUPTS_ENABLED)!=0,smc_read(ixRCU_UC_EVENTS)),5)
            ev.setdefault('waits',[]).append(w)
            if not w['pass']:
                w2=wait_for('boot_seq_done',lambda:((smc_read(ixRCU_UC_EVENTS)&BOOT_SEQ_DONE)!=0,smc_read(ixRCU_UC_EVENTS)),30)
                ev['waits'].append(w2)
                if not w2['pass']: raise RuntimeError('protected-mode RCU/boot sequence timeout')
            msg=send_msg(PPSMC_MSG_Test,0x20000,timeout=15)
            ev['testMessage']=msg
            if not msg['pass']: raise RuntimeError(f"PPSMC_MSG_Test failed/timed out resp={msg['response']}")
            w=wait_for('smu_done',lambda:((smc_read(ixSMU_STATUS)&SMU_DONE)!=0,smc_read(ixSMU_STATUS)),15)
            ev['waits'].append(w)
            status=smc_read(ixSMU_STATUS)
            ev['smuStatusAfterTest']=hex(status)
            if not w['pass'] or not (status&SMU_PASS): raise RuntimeError(f'SMU test status failure status={status:x}')
            if args.stop_after=='test':
                ev['result']='PASS_STOP_AFTER_TEST'
                return 0
            smc_write(ixFIRMWARE_FLAGS,0)
            rst=smc_read(SMC_SYSCON_RESET_CNTL); smc_write(SMC_SYSCON_RESET_CNTL,rst|1)
            rst=smc_read(SMC_SYSCON_RESET_CNTL); smc_write(SMC_SYSCON_RESET_CNTL,rst&~1)
            ev['actions'].append({'action':'protection-phase2-reset-toggle','resetAfter':hex(smc_read(SMC_SYSCON_RESET_CNTL))})
        w=wait_for('firmware_interrupts_enabled',lambda:((smc_read(ixFIRMWARE_FLAGS)&INTERRUPTS_ENABLED)!=0,smc_read(ixFIRMWARE_FLAGS)),20)
        ev.setdefault('waits',[]).append(w)
        ev['post']=hxmap(snapshot())
        postraw={k:int(v,16) for k,v in ev['post'].items()}
        ev['analysis']={'smcRunning':smc_running(postraw),'firmwareInterruptsEnabled':bool(postraw['ixFIRMWARE_FLAGS']&INTERRUPTS_ENABLED),'pc':hex(postraw['ixSMC_PC_C'])}
        if not w['pass'] and not ev['analysis']['smcRunning']:
            raise RuntimeError('SMC firmware initialization timeout')
        ev['result']='PASS_SMC_STARTED' if (w['pass'] or ev['analysis']['smcRunning']) else 'FAIL_SMC_NOT_STARTED'
        return 0 if ev['result'].startswith('PASS') else 2
    except Exception as e:
        ev['result']='FAIL'
        ev['error']=str(e)
        try: ev['failureSnapshot']=hxmap(snapshot())
        except Exception as ee: ev['failureSnapshotError']=str(ee)
        print('FAIL',e,file=sys.stderr)
        return 1
    finally:
        ev['finishedAt']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(ev,indent=2,sort_keys=True)+'\n')
        print(json.dumps({'result':ev.get('result'),'output':str(out),'mode':ev.get('mode'),'analysis':ev.get('analysis'),'uploadSeconds':ev.get('upload',{}).get('totalSeconds')},indent=2))

if __name__=='__main__': sys.exit(main())
