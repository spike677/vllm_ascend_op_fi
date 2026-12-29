"""Read back the unarmed instance and compare the paired, free-running answers."""
import json
import math
from pathlib import Path

from . import dedicated_effects as effects, ep_wave_review as waves, visual_cases as cases
from .dedicated_review import require
from .paired_q4 import audit


def control(doc,api,program,plan,owners,names,*,archive,model,wheel,implementation,image):
    from fault_injection.b3.service_expert_replica import verify_inputs
    run=api['frontend']['run']
    require(len(names)==2 and len(api['sites'])==2 and
            all(set(x['sites'])==set(names) for x in api['sites']),'CONTROL_SCOPE')
    for name in names:
        sites=[s['sites'][name] for s in api['sites']]
        require(all('permit' not in s and s['reason']=='ValueError SERVICE_READ_ONLY'
                    for s in sites),'CONTROL_GRANT')
        verify_inputs(sites,owners,name,layered=False)
    audit(doc('initial'),[api])
    audit(doc('pre-traffic'),[api])
    ids=set()
    lengths=[]
    for g in range(4):
        for stage in range(3):
            for i,(indices,hashes) in enumerate(zip(plan['indices'],plan['hashes'],strict=True)):
                label=f'plain-{g}-{stage}-{i}'
                lengths.extend(waves.answers(doc(label),indices,hashes,ids))
                audit(doc(label+'-idle'),[api])
    audit(doc('ending'),[api])
    require(doc('completed')==dict(run=run,plugin=False,qualification_granted=False,results=[
        dict(cycle=g,run=run,authorized=False,injections=0,passes=3) for g in range(4)]),'CONTROL_RESULTS')
    release=doc('release')
    require(release['exit']==0 and release['removed'] is True and release['completed']==4,'CONTROL_RELEASE')
    return dict(mode='no-grant.1',protocol=plan['protocol'],model=model,image=image,archive=archive,
                wheel=wheel,implementation=implementation,run=run,api_boot=api['api_boot'],
                worker_boots=[s['boot'] for s in api['identity']],argv=program,release=release,
                responses=len(ids),cache_hits=sum(c>0 for _,c in lengths),cycles=4,passes=12,waves=48,
                pre_grant=True,isolated_injection=False,qualification_granted=False,
                reviewer={p.name:effects.sha(p.read_bytes()) for p in
                          [Path(__file__),Path(waves.__file__),Path(cases.__file__),
                           Path(__file__).with_name('qsa_producer_review.py'),
                           Path(__file__).with_name('dedicated_review.py'),
                           Path(__file__).with_name('paired_q4.py')]})


def response(row,images):
    i=row['index']
    r=effects.parse_request(row['response'],cases.route_request(images,i),
                            i,row['input_sha256'],sorted_body=True)
    require(r['tokens']==row['tokens'],'ANSWER_CHANGED')
    return r


def triple(rows):
    report=effects.compare(*rows)
    require(len(set(report['cached']))==1,'CACHE_DIFFERENCE')
    report.update(input_sha256=rows[0]['request'],prompt_sha256=rows[0]['prompt'],
                  tokens=[r['tokens'] for r in rows])
    return report


def aggregate(pairs):
    """Token-weighted, identical mask for all three phases. Never fill missing scores."""
    n=sum(x['scored_tokens'] for x in pairs)
    report=dict(samples=len(pairs),complete=sum(x['scored_tokens']==len(x['tokens'][0]) for x in pairs),
                requested=sum(len(x['tokens'][0]) for x in pairs),effective=n,
                missing_or_nonfinite=sum(x['common_prefix']-x['scored_tokens'] for x in pairs),
                diverged=sum(len(x['tokens'][0])-x['common_prefix'] for x in pairs),
                on_changed=sum(x['on_first'] is not None for x in pairs),
                off_changed=sum(x['off_first'] is not None for x in pairs))
    if n:
        nll=[math.fsum(x['scored_tokens']*x['nll'][j] for x in pairs if x['scored_tokens'])/n
             for j in range(3)]
        delta=[v-nll[0] for v in nll[1:]]
        exp=lambda x:math.exp(x) if x<709 else None
        report.update(nll=nll,ppl=list(map(exp,nll)),delta_nll=delta,ppl_ratio=list(map(exp,delta)))
    return report


def locate(row,off):
    """Search only the same wave, slot, canonical body, prompt and prefix cache state."""
    require(all(x['image']==row['index'] and x['request']==row['input_sha256'] and
                x['prompt']==row['prompt_sha256'] and x['cached']==row['cached'][0] for x in off),
            'CONTROL_PROMPT')
    tokens=[x['tokens'] for x in off]
    return dict(sequences=tokens,distinct=len(set(map(tuple,tokens))),
                matching_passes=[[i for i,v in enumerate(tokens) if v==t] for t in row['tokens']])


def analysis(active,plain=None):
    """Re-audit the original two archives, retaining separate service identities."""
    from .qsa_producer_review import review
    on=review(active)
    require(on['route_waves']==cases.ROUTE_WAVES and len(on['dual_pass'])==2 and
            len(on['cycles'])==4,'PAIRED_TRIAL')
    ref=review(plain) if plain is not None else None
    a=effects.Archive(active)
    b=None
    try:
        images=json.loads(a.read('in/images.json'))
        if ref:
            b=effects.Archive(plain)
            start,=a.doc('startup')
            require(ref['mode']=='no-grant.1' and ref['run']!=on['run'] and
                    ref['api_boot']!=start['api_boot'] and ref['protocol']==on['route_waves'] and
                    not set(ref['worker_boots']).intersection(r['boot'] for r in start['identity']) and
                    all(ref[k]==on[k] for k in ('model','image','wheel','implementation')) and
                    ref['argv']==a.doc('starting')['argv'] and
                    a.read('in/images.json')==b.read('in/images.json') and
                    set(a.inputs)==set(b.inputs) and
                    {k for k in a.inputs if a.inputs[k]!=b.inputs[k]}=={'profile.json','dedicated_trial.py'} and
                    a.doc('warmup')[0]['input_sha256']==b.doc('warmup')[0]['input_sha256'],'CONTROL_INSTANCE')
        cycles=[]
        for cycle in on['cycles']:
            label=('dcat-' if cycle['program']=='dcat' else 'cfe-')+cycle['public'].split('.')[-1]
            paired=[]
            for i,wave in enumerate(cycle['waves']):
                def saved(name):
                    return a.doc(label+'-'+(f'paired-{name}-{i}' if i else name))
                phases=saved('base'),a.doc(label+f'-wave-{i}'),saved('restored')
                controls=([b.doc(f'plain-{g}-{t}-{i}') for g in range(4) for t in range(3)] if b else None)
                for j,rows in enumerate(zip(*phases,strict=True)):
                    item=triple([response(row,images) for row in rows])
                    marker=wave['answers'][j]
                    require(all(item[k]==marker[k] for k in ('index','input_sha256','tokens','on_first','off_first')),
                            'PAIRED_RESPONSE')
                    if controls is not None:
                        item['unarmed']=locate(item,[response(x[j],images) for x in controls])
                    item.update(wave=i,order=j)
                    paired.append(item)
            cycles.append(dict(program=cycle['program'],variant=cycle['variant'],generation=cycle['generation'],
                               statistics=aggregate(paired),records=paired))
        return dict(archive=on['archive'],run=on['run'],wheel=on['wheel'],implementation=on['implementation'],
                    control=ref,scope='same generated token prefix only',matching_scheduler_steps_proven=False,
                    per_request_expert_attribution=False,teacher_forced=False,qualification_granted=False,
                    phases=['baseline','injected','restored'],cycles=cycles,
                    analysis_sha256=effects.sha(Path(__file__).read_bytes()),
                    parser_sha256=effects.sha(Path(effects.__file__).read_bytes()))
    finally:
        a.file.close()
        if b:b.file.close()
