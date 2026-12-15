"""An independent zero-write pass must precede each private intervention."""
def paired_run(rpc,request,paused,resume,save,call,case,world,session,manifest,model):
    i=case['row']
    prefix='row'+str(i)+'-'
    evidence={}
    before=request('base')
    require(before==request('repeat'),'UNSTABLE')
    site=None
    for stage in ('observe','inject'):
        pre='control-' if stage=='observe' else ''
        paused()
        identity=rpc('identity',pre,stage)
        current=identity[0]['target']
        require(site is None or current==site,'SITE_DRIFT')
        site=current
        rpc('arm',pre,stage)
        resume()
        try:y=request(pre+'fault')
        finally:
            paused()
            records=rpc('disarm',pre,stage)
            rpc('clean',pre,stage)
            rpc('verify',pre,stage)
            resume()
        after=request(pre+'after')
        call('/health')
        require(after==before,'DRIFT')
        live=stage=='inject'
        if not live:require(y==before,'OBSERVE_DRIFT')
        counts=evidence[stage]=[r['counts'] for r in records]
        require(len(counts)==world,'RANK_SET')
        for w,c in zip(counts,evidence['observe']):
            require(w['owner']==session and w['mode']==i and w['site']==site['site'],'OWNER_OR_SITE')
            validate_pair(i,w,c,live)
    save(prefix+'result',dict(model=model,row=i,variant=case['variant'],site=site,request=case['request'],
         manifest=manifest,before=before,fault=y,after=after,control=evidence['observe'],
         counts=evidence['inject'],qualification_granted=False))

def validate_pair(i,w,c,live):
    require(__debug__ and w['restored'] and not w.get('gap') and not w.get('failed') and not w.get('failures'),'PROOF')
    require(w['mode']==i and w['writes']==int(live) and w['reads']==w['calls']==1,'COUNTS')
    require(w['changed']>0 if live else w['changed']==0,'DELTA')
    if i in (6,15,22):verify_rope(w,c,i,live)
    elif i==26:verify_destination(w,c,live)
    elif i==28:verify_mass(w,c,live)
    else:raise RuntimeError('ROW')
