#!/usr/bin/env python3
from pathlib import Path
import json,sys
p=str(Path(__file__).resolve().parents[2] / 'evidence/gmc/bar0-vram-aperture-proof.json')
d=json.load(open(p))
assert d['result']=='PASS_BAR0_VRAM_APERTURE'
assert len(d['tests'])>=3 and all(t['pass'] and t['post_hdp']==t['magic'] for t in d['tests'])
g=d['post_gates']
assert g['config_memsize_mb']==4096
assert int(g['mc_seq_misc0'],16)&0x80
assert int(g['mc_vm_fb_location'],16)&0xffff
assert int(g['bif_fb_en'],16)&3==3
assert not(int(g['blackout'],16)&1)
print('BAR0_VRAM_EVIDENCE_PASS offsets='+','.join(t['offset'] for t in d['tests']))
