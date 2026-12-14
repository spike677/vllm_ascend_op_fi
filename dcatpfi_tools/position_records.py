"""Build per-site records from detached observations and immutable trial receipts."""
from .records import CapabilityRecords, digest
from .position_admin import recognize, require


def register(db, plan, recipes, facts, read, manifest, *, trial=True):
    rows = recognize(plan, recipes, facts)
    require(plan['rows']==rows==read('decisions'), 'FORECAST_DRIFT')
    for name,row in rows.items():
        sites=row['sites']
        db.recognize(name, conditions=sites[0]['checks'] if sites else {}, reason=row['reason'],
                     sites=sites, cost=row['category'], forecast=row, source=plan['discovery'])
        if not trial:
            continue
        for i,site in enumerate(row['trials']):
            key=name+'--'+str(i)
            by_rank={w['rank']:w for w in facts}
            armed={w['rank']:w for w in read(key+'-arm')}
            closed=read(key+'-close')
            out=read(key+'-outcome')
            keys=['base',key+'-arm',key+'-close',key+'-restored',key+'-outcome','plan','census14-end']
            for label,choice in [('base','baseline'),(key+'-restored','after'),(key+'-fault','fault')]:
                if choice=='fault':
                    if not out[choice]:continue
                    keys.append(label)
                require(read(label)['choices'][0]['token_ids']==out[choice], 'TOKEN_PROOF')
            require(out['baseline']==out['after'] and len(out['after'])==4,'RECOVERY_REQUIRED')
            workers=[]
            for w in closed:
                rank=w['rank']
                require(w['pid']==by_rank[rank]['pid']==armed[rank]['pid'] and w['name']==name
                        and w['site']==site and w['restored'],'DEPLOYMENT_DRIFT')
                reason=w.get('error') or armed[rank].get('error') or str(out['error'] or '')
                consumed=bool(w['writes'] and w['writes']==w['reads']==len(w['consumers']) and not w['failed'])
                valid=bool(not reason and out['fault'] and len(out['fault'])==4)
                if not reason and not w.get('non_owner'):
                    if not w['writes']:reason='没有命中'
                    elif not w['changed']:reason='写入未改变字节'
                    elif not consumed:reason='消费链不完整'
                workers.append(dict(w,opened='error' not in armed[rank],read=consumed,
                       vocab_start=by_rank[rank]['geometry']['vocab'][0],reason=reason,
                       token_changed=out['baseline']!=out['fault'] if valid else None,
                       failed=w['failed'] if valid else 1))
            evidence=digest({k:manifest[k+'.json'] for k in keys})
            db.validate(name,workers,site=site,evidence=evidence,origin='BLUE')
    return db.rows()


def identity(inputs, launch):
    files=inputs['files']
    return dict(image_sha256=inputs['image'].split(':')[1],
                package_content={k:v for k,v in files.items() if k.endswith('.whl')},
                model_config_sha256=files['config.json'],quantization_sha256=files['quant_model_description.json'],
                adapter_sha256=digest({f:files[f] for f in ('position_admin.py','position_matcher.py','recipes.json','plan.json')}),
                launch=dict(tp=2,ep=2,arguments=launch[launch.index('--tensor-parallel-size'):],
                            service=files['service.sh']))
