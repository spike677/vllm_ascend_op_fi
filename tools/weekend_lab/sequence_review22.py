"""Inspect the matched deployment before grant and independently without any plugin."""
from collections import Counter
import json
from statistics import median

from paired_output21 import OUTPUT, audit, closed_artifacts, check, diff, pack, read, read_case, sha, summarize, values
from sequence_control22 import WIDTHS, recipe, verify
from service_plain_review20 import original_args
from service_trial21 import QSA_WHEEL


def idle_status(doc, expected):
    ids=doc['identity']
    check(doc['service']==expected['service'] and ids==expected['identity']
          and [v['rank'] for v in ids]==[0,1] and all(v['tp']==[0,1] for v in ids)
          and doc['exit_code']==0 and doc['inflight']==0 and doc['active_key'] is None
          and not doc.get('qualification_granted'), 'CONTROL_OWNERSHIP')
    check([v['rank'] for v in doc['ranks']]==[0,1],'CONTROL_MEMBERS')
    for rank in doc['ranks']:
        x=rank['value']
        check(rank['ok'] and x['owner'] is None and x['report'].get('idle') is True
              and x['report']['pins']==0, 'CONTROL_BINDING')


def timeline(samples, design):
    verify(design,design['prompts'])
    check(len(samples)==len(design['starts']),'SCHEDULE_COUNT')
    start=samples[0]['started']
    drift=[]
    for i,(s,at) in enumerate(zip(samples,design['starts'],strict=True)):
        width=WIDTHS[i%len(WIDTHS)]
        check(s['started']<=s['ended'] and (not i or samples[i-1]['ended']<=s['started'])
              and s['prompt_sha256']==sha(pack(design['prompts'][:width]))
              and len(s['answers'])==width and s['cached']==0, 'SCHEDULE_ORDER')
        drift.append(round(s['started']-start-at,5))
    return dict(count=len(samples),answer_count=sum(len(s['answers']) for s in samples),
                first_to_last_seconds=samples[-1]['started']-start,
                max_abs_error=max(map(abs,drift)),median_abs_error=median(map(abs,drift)),
                observed_minus_planned_seconds=drift)


def control(tag, plain, reference, design):
    get,sample,run,review,d,h=(read_case if plain else closed_artifacts)(tag)
    end=get('sequence-end')
    protocol=sha(json.dumps(design,sort_keys=True).encode())
    index=json.loads(d['in/inputs.json'])
    check(run['build']['sha256']==QSA_WHEEL and review['no_process_after']==[2,5]
          and end['no_grant'] is True and end['plain'] is plain
          and index['control-sequence.json']==protocol==end['sequence_sha256']
          and get('listener')['business_status']==404 and not get('listener')['measure'], 'SCOPE')
    proof={}
    if plain:
        check(not run['plain_preflight']['plugin'] and get('completed')['plain']
              and end['identity'] is None and get('release')['reason']=='plain' and
              not any(k in d for k in ('device/identity.json','device/scoped-trial.json',
                                        'device/sequence-before.json','device/sequence-after.json')),
              'EXTENSION_PRESENT')
        original_args(get('completed')['argv'],reference['entry'])
    else:
        # qread3 completed the control phase but not admission. Do not promote a failed
        # run to FINISHED or reuse any supposed injection evidence.
        check(tag=='qread3' and run['device']['result']=='FAILED'
              and run['archive']=='407c06270acfd11fa762d97c1a4d5779ded76567300dd88aa5e9e07b0a374be6'
              and get('release')['reason'].startswith('admission_setup:ValueError:UNREVIEWED_SITE:')
              and not any(k.startswith('device/attempt-') or k in ('device/scoped-trial.json',
                      'device/initial.json','device/identity.json') for k in d),'ONLY_BEFORE_ADMISSION')
        preflight=run['native_preflight']
        check(preflight['plugin'] and not preflight['measure'] and preflight['launch']==reference['entry'],
              'PLUGIN_IDENTITY')
        before=get('sequence-before')
        identity=dict(service=before['service'],workers=before['identity'],arguments=preflight['launch'][2:],
                      build=h['in/build.json'],profile=index['profile.json'])
        check(end['identity']==sha(json.dumps(identity,sort_keys=True).encode()), 'CONTROL_IDENTITY')
        site=get('read-only')['sites']['b3.row20.input_buffer_swap']['discovery']
        check(set(site)=={'0','1'} and all('Readers.__init__' in x['reason']
              and "'source'" in x['reason'] for x in site.values()),'DISCOVERY_FAILURE')
        for phase in ('sequence-before','sequence-after'):
            idle_status(get(phase),get('sequence-before'))
            proof[phase]=h['device/'+phase+'.json']
        check(get('sequence-before')['identity']==get('read-only')['identity']
              and all(v['runtime']==reference['runtimes'][v['rank']]
                      for v in get('sequence-before')['identity']), 'CONTROL_RUNTIME')
    check(run['model']==reference['model'] and run['device']['image']==reference['image'], 'DEPLOYMENT')
    samples=[sample(f'sequence-{i:02d}-{j}') for i in range(19) for j in range(6)]
    timing=timeline(samples,design)
    check(sample('warm-up')['ended']<=samples[0]['started'], 'WARMUP_ORDER')
    pairs=list(zip(samples[::6],samples[5::6],strict=True))
    info=dict(window=tag,plain=plain,no_grant=True,run_result=run['device']['result'],
              admission_error=review.get('failure'),injection_evidence=False,archive=run['archive'],inputs=run['inputs'],
              schedule_sha256=protocol,idle_receipts=proof,timing=timing,raw_sha256=[x['raw_sha256'] for x in samples],
              paired=summarize(pairs,[reference['warm'],sample('warm-up')],reference['clean']),
              warm_changes=diff(reference['warm'],sample('warm-up')))
    return info,samples


def distribution(xs):
    values=Counter()
    for x in xs:
        for i,a in enumerate(x['answers']):
            values[i,tuple(a['tokens']),a['text']]+=1
    return [dict(index=i,tokens=list(t),text=s,count=n) for (i,t,s),n in sorted(values.items())]


def alternatives(pairs,controls,design):
    """Keep identical full arrays and identical prompt with a different array separate."""
    entries=[]
    base_hash=sha(pack(design['prompts'][:3]))
    for step,(one,two) in enumerate(pairs):
        check(one['prompt_sha256']==two['prompt_sha256']==base_hash,'THREE_PROMPTS')
        for i in diff(one,two):
            wanted=two['answers'][i]
            def same(sample):
                return i<len(sample['answers']) and all(sample['answers'][i][k]==wanted[k] for k in ('tokens','text'))
            sources={}
            for name,items in controls.items():
                matches=[]
                for s in items:
                    width=len(s['answers'])
                    check(s['prompt_sha256']==sha(pack(design['prompts'][:width])),'PREFIX_DRIFT')
                    if same(s):
                        matches.append(dict(label=s['label'],same_array=s['prompt_sha256']==base_hash,
                                            choices=width,raw_sha256=s['raw_sha256']))
                exact=[v for v in matches if v['same_array']]
                other=[v for v in matches if not v['same_array']]
                sources[name]=dict(same_array_count=len(exact),other_width_count=len(other),
                                   same_array_example=next(iter(exact),None),other_width_example=next(iter(other),None))
            next_answer=None if step+1==len(pairs) else pairs[step+1][0]
            entries.append(dict(step=step,index=i,text=wanted['text'],tokens=wanted['tokens'],
                       before_sha256=one['raw_sha256'],after_sha256=two['raw_sha256'],
                       present_before_at=[j for j,(a,_) in enumerate(pairs[:step]) if same(a)],
                       present_at_next_baseline=same(next_answer) if next_answer else None,controls=sources))
    return entries


def review(extension='qread3', plain='plainq4'):
    get,_,run,_,d,_=read_case('qad2')
    previous=audit('qad2','plainq2','plainq3')
    check(sha(pack(previous))==sha((OUTPUT/'qad2-paired.json').read_bytes()),'PREVIOUS_RESULTS')
    warm,clean=previous['original']
    ref=dict(entry=get('identity')['entry'],runtimes=[v['runtime'] for v in get('initial')['identity']],
             model=run['model'],image=run['device']['image'],warm=warm,clean=clean)
    design=recipe(get,d)
    disabled,dx=control(extension,False,ref,design)
    original,ox=control(plain,True,ref,design)
    paired=[x for p in previous['pairs'] for x in p]
    same_width=lambda seq:[s for s in seq if len(s['answers'])==3]
    history=previous['no_extension']
    plain_samples=ox+previous['original']+[history['baseline']]+[s for p in history['pairs'] for s in p]
    field=values(paired)
    return dict(deployment=dict(model=ref['model'],image=ref['image']),matched_archive=run['archive'],
                source_sha256=sha(pack(previous)),source_summary=previous['summary'],
                with_extension_before_grant=disabled,without_extension=original,
                three_choice_distributions=dict(trial_baselines=distribution(paired[::2]),
                    trial_after_clean=distribution(paired[1::2]),before_grant=distribution(same_width(dx)),
                    no_extension=distribution(same_width(ox))),
                changed_answers=alternatives(previous['pairs'],dict(plain=ox,pregrant=dx),design),
                unmatched_without_extension=sorted(field-values(plain_samples)),
                unmatched_either_control=sorted(field-values(plain_samples+dx)),
                full_logits_available=False,qualification_granted=False)


if __name__=='__main__':
    obj=review()
    (OUTPUT/'sequence22.json').write_bytes(pack(obj))
    print(len(obj['unmatched_without_extension']),len(obj['unmatched_either_control']))
    for name in ('with_extension_before_grant','without_extension'):
        s=obj[name]
        print(name,s['timing']['max_abs_error'],s['paired']['pairs_changed'],s['paired']['positions_changed'])
