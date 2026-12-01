#!/usr/bin/env python3
"""Query Polaris10 SMU7 telemetry messages without changing clock/power state."""
import importlib.util,json,sys,time
from pathlib import Path
spec=importlib.util.spec_from_file_location('smc',str(Path(__file__).resolve().parents[2] / 'amd-bridge/scripts/probe-smc-start.py'))
smc=importlib.util.module_from_spec(spec); spec.loader.exec_module(smc)
OUT=(Path(__file__).resolve().parents[2] / 'evidence/smc/smc-telemetry-proof.json')

def query(msg,timeout=5):
    r=smc.send_msg(msg,None,timeout)
    r['returnedArgument']=hex(smc.readreg(smc.mmSMC_MSG_ARG_0))
    r['returnedArgumentDecimal']=int(r['returnedArgument'],16)
    return r

def main():
    ev={'schema':'vulcan.smc-telemetry-proof.v1','startedAt':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    try:
        ev['pre']=smc.hxmap(smc.snapshot())
        msgs={
          'sclkFrequency':0x200,
          'mclkFrequency':0x201,
          'sclkBusy':0x202,
          'mclkBusy':0x203,
          'asicPower':0x204,
        }
        ev['queries']={}
        for name,msg in msgs.items():
            try: ev['queries'][name]=query(msg)
            except Exception as e: ev['queries'][name]={'pass':False,'error':str(e)}
        ev['post']=smc.hxmap(smc.snapshot())
        sclk=ev['queries']['sclkFrequency'].get('returnedArgumentDecimal',0)
        mclk=ev['queries']['mclkFrequency'].get('returnedArgumentDecimal',0)
        ev['analysis']={
          'sclkUnits10kHz':sclk,'sclkMHzApprox':sclk/100.0,
          'mclkUnits10kHz':mclk,'mclkMHzApprox':mclk/100.0,
          'clockResponsesPass':bool(ev['queries']['sclkFrequency'].get('pass') and ev['queries']['mclkFrequency'].get('pass')),
          'smcRunningAfter':smc.smc_running({k:int(v,16) for k,v in ev['post'].items()}),
        }
        ev['result']='PASS_SMC_TELEMETRY' if ev['analysis']['clockResponsesPass'] and ev['analysis']['smcRunningAfter'] else 'FAIL_SMC_TELEMETRY'
        rc=0 if ev['result'].startswith('PASS') else 2
    except Exception as e:
        ev['result']='FAIL';ev['error']=str(e);rc=1
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(ev,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'result':ev['result'],'output':str(OUT),'analysis':ev.get('analysis'),'queries':ev.get('queries')},indent=2))
    return rc
if __name__=='__main__':sys.exit(main())
