"""Replay archived field facts locally; use rehashed perturbations to exercise the verifier."""
import copy
from pathlib import Path
import json
from archive import BASE
from import18 import F,one,package,check,sha
from v4_1214 import OUT as O,pack

def exercise(source,kit,model):
    raw=json.loads(Path(source).read_bytes().split(b' ',1)[1])
    baseline=one(kit,package(raw),blue=True)
    check(baseline['model']==model and len(baseline['observed'])==len(raw['rows']),'POSITIVE')
    failures={}
    def negative(case,row,mutation):
        doc=copy.deepcopy(raw)
        mutation(doc['rows'][str(row)]['facts'])
        result=one(kit,package(doc),blue=True)
        bad=result['rows'][str(row)]
        check(not bad['observed'] and bad['status']=='NEEDS_REVIEW','MISSED:'+case)
        check(set(result['observed'])==set(baseline['observed'])-{row},'OTHER_ROWS')
        failures[case]=bad['diagnostic']
    if model=='q4' and set(raw['rows'])=={'10'}:
        negative('missing_choice',10,lambda t:t['inject-health']['choices'].pop())
        negative('batch_boundary',10,lambda t:t['inject-close'][1]['steps'][0]['frame'].update(count=0))
        negative('unmatched_request',10,lambda t:t['inject-close'][1]['steps'][0]['per_request'][0].update(id='other'))
    elif model=='q4' and set(raw['rows'])=={'16','17','32'}:
        negative('no_base_chat',32,lambda t:t.pop('base0-chat'))
        negative('missing_vision_consumer',17,lambda t:t['inject-close'][0].update(reads=0))
        negative('reused_vision_health',16,lambda t:t['inject-health-chat'].update(id=t['inject-chat']['id']))
    elif model=='q4' and set(raw['rows'])=={'38'}:
        negative('native_not_idle',38,lambda t:t['inject-audit'][0].update(native_idle=False))
        negative('wrong_order',38,lambda t:t['inject-close'][1]['steps'][0]['log'][0].update(order=-1))
        negative('changed_input',38,lambda t:t['inject-close'][1]['steps'][0].update(caller_preserved=False))
        negative('quantization',38,lambda t:t['inject-close'][1]['steps'][0].update(reference='invalid'))
    elif model=='q4':
        negative('removed_rank',2,lambda t:t['inject-audit'].pop())
        negative('invalid_read',18,lambda t:t['inject-close'][0].update(reads=0))
        negative('invalid_shard',12,lambda t:t['inject-close'][1].update(non_owner=False))
        negative('failed_restore',21,lambda t:t['inject-close'][0]['proof'][0].update(restored_sha256='0'*64))
        negative('kv_bytes',14,lambda t:t['inject-close'][0]['steps'][0].update(restored=[]))
        negative('kv_slots',40,lambda t:t['inject-close'][0]['steps'][0].update(mapping=[]))
        negative('wrong_row',6,lambda t:t['inject-close'][0]['steps'][0].update(source=[4094,4095,4096]))
        negative('wrong_origin',22,lambda t:t['inject-close'][0]['steps'][0].update(source=[0]))
        negative('unknown_attachment',26,lambda t:t['inject-arm'][0].update(site='missing'))
        negative('worker_changed',7,lambda t:t['observe-close'][1].update(pid=0))
        negative('idle_missing',13,lambda t:t['observe-audit'][0].update(idle=None))
        negative('unrecorded_change',19,lambda t:t['observe-close'][1].update(writes=1))
        negative('reused_health',11,lambda t:t['inject-health'].update(id=t['inject']['id']))
        negative('new_wrapper',3,lambda t:t['discovery'][1].update(overrides=['unexpected']))
        negative('unreported_source',30,lambda t:t['discovery'][1].update(files={}))
    else:
        negative('removed_rank',2,lambda t:t['clean'].pop())
        negative('invalid_read',18,lambda t:t['disarm'][0]['counts'].update(reads=0))
        negative('failed_restore',21,lambda t:t['disarm'][0]['counts'].update(restored=False))
        negative('missing_zero_control',6,lambda t:t.pop('control-disarm'))
        negative('paired_owner',15,lambda t:t['disarm'][1]['counts'].update(owner='wrong'))
        negative('wrong_target',26,lambda t:t['verify'][0].update(target=None))
        negative('wrong_route',28,lambda t:t['route'].update(route='wrong'))
        negative('boot_change',22,lambda t:t['clean'][0].update(boot='wrong'))
        negative('wrong_selector',13,lambda t:t['trial-untrace'][0]['trace']['example'].update(operator='forward'))
        negative('wrong_projection',23,lambda t:t['trial-untrace'][1]['trace']['example'].update(site='other'))
        negative('unremoved_trace',23,lambda t:t['trial-untrace'][0]['trace'].update(removed=False))
        negative('bad_tp',38,lambda t:t['scan-identity'][0]['runtime'].update(tp_rank=101))
        negative('idle_missing',13,lambda t:t['verify'][1].update(idle=None))
    return dict(source=baseline['facts_sha256'],observed=baseline['observed'],isolated_negative_results=failures)

def execute(rev):
    from release18 import CONFIG
    m=rev.split('-')[0]
    z=F/(m+'-field18-'+CONFIG[m][1]+'.zip')
    meta=json.loads((O/'review18'/(rev+'-review.json')).read_bytes())
    pin=meta['facts_sha256'].encode()
    f,=[p for p in (BASE.parent/'blue18').glob(rev+'-facts*.txt') if p.read_bytes()[:64]==pin]
    check(meta['zip_sha256']==sha(z.read_bytes()),'RECEIPT_ZIP')
    report=exercise(f,z,m)
    doc=dict(model=m,zip_sha256=sha(z.read_bytes()),facts=report,qualification_granted=False,
           unit='postprocess-only',verifier_sha256=sha(Path(__file__).with_name('import18.py').read_bytes()))
    name=m if m!='q4' or len(report['observed'])>3 else m+'-'+meta['profile']
    (O/'review18'/(name+'-return-negative.json')).write_bytes(pack(doc))
    print(m,len(report['observed']),len(report['isolated_negative_results']),'PASS')

if __name__=='__main__':
    import sys
    for rev in sys.argv[1:]:execute(rev)
