"""Two original TP2 protocol checks, separated from new deployment identities."""
from ledger_positions import *
from review_1214 import review
from match_positions import generic,component

def import_pair(model,rev):
    report=review(model,rev)
    raw=BASE/f'dcat-blue-1214-{model}-{rev}'
    plan,files=check(raw)
    identity=dict(image_sha256=plan['image'].split(':')[1],
        package_content={k:v for k,v in files.items() if k.endswith('.whl')},
        model_config_sha256=files['config.json'],quantization_sha256=files['quant_model_description.json'],
        adapter_sha256=digest({k:files[k] for k in files if k.startswith('trial_worker') or k=='control.py'}),
        launch=dict(tp=2,ep=2,arguments=read(raw,'launch')[read(raw,'launch').index('--tensor-parallel-size'):],
                    service=files['service.sh']))
    db=CapabilityRecords(OUT/'capability-records.json',model+'-paired',identity)
    for name,item in report['trial'].items():
        g=name.startswith('generic.')
        site=generic('@logits',None,True,True) if g else component('@tp.all_reduce',True,None,True,True,True)
        db.recognize(name,conditions=site['checks'],sites=[site],reason='历史开发协议，未测位置未知，不计入预测统计',
                     source=sha((OUT/(raw.name+'-input.json')).read_bytes()))
        workers=[dict(rank=i,opened=True,read=c['reads']==c['writes']>0,reads=c['reads'],writes=c['writes'],
                      changed=c['changed'],failed=c['failures'],effect=item['fault']!=item['before'],
                      restored=item['before']==item['after']) for i,c in enumerate(item['events'])]
        db.validate(name,workers,evidence=report['blue_receipt'],origin='BLUE')
    print('\n'.join(db.display()))
if __name__=='__main__':
    import_pair('v4','probe-r2')
    import_pair('v41','probe-r4')
