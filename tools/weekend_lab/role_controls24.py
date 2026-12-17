"""Separate short arrays and mixed lengths. These controls have no grading authority."""
import sys

from paired_output21 import read_case, summarize, diff, values
from q4_compare19 import pack
from q4_preflight19 import check
from service_audit20 import validate_archive
from service_plain_review20 import compare
from service_recovery20 import check_clean
from service_review20 import OUTPUT
from service_trial21 import ROLE_WHEEL, ALIAS_WHEEL, CACHE_WHEEL, KEY_WHEEL, MLP_WHEEL, MOE_WHEEL, TAIL_WHEEL, GATE_WHEEL, VOCAB_WHEEL, ORDER_WHEEL, OUTPUT_WHEEL, RANGE_WHEEL, DESTINATION_WHEEL, MASS_WHEEL, text_waves
from sequence_control22 import PHASES, WIDTHS


def pairs_report(observed, reference, extra=()):
    check(observed and reference, 'PAIRS')
    baseline=reference[0][0]
    under_test=summarize(observed,[],baseline)
    normal=summarize(reference,[],baseline)
    pool=[x for pair in reference for x in pair]+list(extra)
    for item in pool:
        diff(baseline,item)
    seen=values(pool)
    def describe(item):
        unseen=sorted(i for _,i,_,_ in values([item])-seen)
        return dict(name=item['label'],raw_sha256=item['raw_sha256'],outside=unseen,
                    answers=[dict(tokens=a['tokens'],text=a['text'],top5=a['first_top5'])
                             for a in item['answers']])
    return dict(query_sha256=baseline['prompt_sha256'],control=normal,observed=under_test,
                control_raw=[x['raw_sha256'] for x in pool],
                queries=[dict(base=describe(a),restored=describe(b)) for a,b in observed],
                repeated_unseen_after_clean=[(i,p) for i,(_,b) in enumerate(observed[1:],1)
                   for p in describe(b)['outside'] if p in describe(observed[i-1][1])['outside']
                   and b['answers'][p]['tokens']==observed[i-1][1]['answers'][p]['tokens']])


def validate_mix(batch, suffix):
    check([len(x) for x in batch]==[4098,64,64] and batch==text_waves()[-1], 'MIXED_CONTENT')
    for step in range(6):
        key=f'paired-long-{step:02d}-'
        for state, prompts, salt in [('base',batch,key+'base' if step else None),
                *((f'work-{i}',p,key+'work') for i,p in enumerate(text_waves())),
                ('restored',batch,key+'restored')]:
            doc=suffix(key+state)
            check(doc['prompts']==prompts and doc.get('cache_salt')==salt, 'MIXED_PHASE')
            check(doc['cached']==0,'MIXED_COLD')
    warm=suffix('paired-long-warm')
    # OpenAI completion/serving.py:667-668,766-773 reports only the last
    # choice. Do not infer the cache state of the first long sequence.
    check(warm['prompts']==batch and warm.get('cache_salt')==key+'restored'
          and type(warm['cached']) is int and 0<=warm['cached']<=len(batch[-1]),'LAST_CHOICE_COUNTER')
    return dict(reported=warm['cached'],choice=len(batch)-1,long_hit=None,verified=False,
                original_error='MIXED_WARM',source_sha256='c791ef7707b7b22832d223857a35948e8f901750178b71c3f19b3400c4b4ed99')


def review(current,plain):
    get,sample,run,reviewed,data,hashes=read_case(current)
    original,test,control,_,_,_=read_case(plain)
    # The control runs without any plugin, Worker extension or installed product.
    # compare() checks image, model, CLI (apart from plugin registration) and API.
    artifact=run['build']['sha256']
    alias=artifact==ALIAS_WHEEL
    mlp=artifact==MLP_WHEEL
    moe=artifact==MOE_WHEEL
    tail=artifact==TAIL_WHEEL
    proxy=artifact==OUTPUT_WHEEL
    destination=artifact==DESTINATION_WHEEL
    mass=artifact==MASS_WHEEL
    cancellation=artifact==RANGE_WHEEL
    order=artifact==ORDER_WHEEL
    vocab=artifact==VOCAB_WHEEL
    gate=artifact==GATE_WHEEL
    cache=artifact in (CACHE_WHEEL,KEY_WHEEL)
    check(artifact in (ROLE_WHEEL,ALIAS_WHEEL,CACHE_WHEEL,KEY_WHEEL,MLP_WHEEL,MOE_WHEEL,TAIL_WHEEL,GATE_WHEEL,VOCAB_WHEEL,ORDER_WHEEL,OUTPUT_WHEEL,RANGE_WHEEL,DESTINATION_WHEEL,MASS_WHEEL) and control['build']['sha256']==ROLE_WHEEL and
          all(r['profile']=='q4-tp2' and r['hardware']=='Ascend910B4' and r['prefix']
              and r['capacity']==8 and r['async_scheduling'] for r in reviewed['profiles']),'ROLE_PROFILE')
    comparison=compare(plain,current)
    validate_archive(data,get,hashes,run)
    check(run['validated']==reviewed['validated'] and len(run['validated'])==(2 if mass or destination or cancellation or proxy or order or vocab or gate or alias or mlp or tail else 4 if cache or moe else 11),'REPLAY')
    if alias:
        check(sorted((x['row'],x['mode']) for x in run['validated'])==[(15,'cfe'),(15,'dcat')],'ALIAS_COHORT')
    if proxy:
        check(sorted((x['row'],x['mode'],x['primitive']) for x in run['validated'])==
              [(23,p,'output_inf') for p in ('cfe','dcat')],'OUTPUT_COHORT')
    if mass:
        check(sorted((x['row'],x['mode'],x['primitive']) for x in run['validated'])==
              [(28,p,'first_key_mass') for p in ('cfe','dcat')],'KEY_MASS_COHORT')
    if destination:
        check(sorted((x['row'],x['mode'],x['primitive']) for x in run['validated'])==
              [(26,p,'attention_residual') for p in ('cfe','dcat')],'DESTINATION_COHORT')
    if cancellation:
        check(sorted((x['row'],x['mode'],x['primitive']) for x in run['validated'])==
              [(39,p,'full_k_cancellation') for p in ('cfe','dcat')],'RANGE_COHORT')
    if order:
        check(sorted((x['row'],x['mode'],x['primitive']) for x in run['validated'])==
              [(19,p,'reverse_bf16') for p in ('cfe','dcat')],'ORDER_COHORT')
    if vocab:
        check(sorted((x['row'],x['mode'],x['primitive']) for x in run['validated'])==
              [(12,p,'vocabulary_int8') for p in ('cfe','dcat')],'VOCAB_COHORT')
    if gate:
        check(sorted((x['row'],x['mode'],x['primitive']) for x in run['validated'])==
              [(3,p,'gate_precision') for p in ('cfe','dcat')],'GATE_COHORT')
    if tail:
        check(sorted((x['row'],x['mode'],x['primitive']) for x in run['validated'])==
              [(41,p,'tail_column') for p in ('cfe','dcat')],'TAIL_COHORT')
    if mlp:
        check(sorted((x['row'],x['mode'],x['primitive']) for x in run['validated'])==
              [(7,p,'mlp_rows') for p in ('cfe','dcat')],'MLP_COHORT')
    prompts=text_waves()[-1]
    warm=None
    if cache:
        check(sorted((x['row'],x['mode']) for x in run['validated'])==
              [(i,p) for i in (14,40) for p in ('cfe','dcat')],'CACHE_COHORT')
    if moe:
        check(sorted((x['row'],x['mode'],x['primitive']) for x in run['validated'])==
              [(r,p,k) for r,k in ((7,'expert_overflow'),(13,'router_round'))
               for p in ('cfe','dcat')],'MOE_COHORT')
    if not (alias or cache or mlp or moe or tail or gate or vocab or order or proxy or cancellation or destination or mass):
        warm=validate_mix(prompts,original)
        last=test('paired-long-warm')
        warm['raw_sha256']=last['raw_sha256']
    keys=sorted([k[7:-9] for k in data if k.startswith('device/attempt-') and k.endswith('/base.json')],
                key=lambda k:get(k+'base')['started'])
    short=[]
    mixed=[]
    proofs={}
    for k in keys:
        result=get(k+'result')
        check(result['state']=='passed' and result['audit'] and result['restored']
              and not result['measure'],'STATE')
        check_clean(get(k+'close'),get(k+'idle'),vocab,vocabulary=vocab)
        for phase in ('open','close'):
            proof=get(k+phase)['evidence']['applied']
            reset=proof['engine']['prefix_reset']
            check(proof['proof']['prefix_reset_verified'] and reset['success'] and
                  not any(reset[x] for x in ('active_sequences','aliases','batch_queue','duplicates',
                          'has_work','live_old_readers','requests','reusable_old_blocks')),'PREFIX_RESET')
        a,b=sample(k+'base'),sample(k+'restored')
        check(bool(diff(a,b))==result['off_token_difference'],'REPLAY_OUTPUT')
        proofs[k]={n:hashes['device/'+k+n+'.json'] for n in ('open','close','idle','result')}
        if get(k+'base')['prompts']==prompts:
            check([get(k+'work-'+str(i))['prompts'] for i in range(4)]==text_waves(),'OBSERVED_WORK')
            mixed.append((a,b))
        else:
            check(all(get(k+phase)['prompts']==original('warm-up')['prompts'][:width]
                      for phase,width in zip(PHASES,WIDTHS,strict=True)),'OBSERVED_SHORT')
            short.append((a,b))
    check((len(short),len(mixed))==((2,0) if mass or destination or cancellation or proxy or order or vocab or gate or alias or mlp or tail else (4,0) if cache or moe else (9,2)),'COHORT')
    def controls(prefix,n):
        return [(test(f'paired-{prefix}{i:02d}-base'),test(f'paired-{prefix}{i:02d}-restored')) for i in range(n)]
    old=[]
    prior={}
    # Only the paced no-extension replay contains the same intermediate waves.
    # Additional identical prompt arrays contribute to the observed set, not the rate.
    paced=[]
    for tag in ('plainq3','plainq4'):
        prior[tag]=compare(tag,current)['original']
        other,ref,_,_,d,_=read_case(tag)
        if tag=='plainq4':
            for i in range(19):
                start=f'sequence-{i:02d}-'
                check(all(other(start+str(j))['prompts']==original('warm-up')['prompts'][:width]
                          for j,width in enumerate(WIDTHS)), 'PACED_SHORT')
                paced.append((ref(start+'0'),ref(start+'5')))
        for name in sorted(d):
            if (name.startswith(('device/paired-','device/sequence-','device/baseline.')) and
                  name.endswith('.json') and other(name[7:-5]).get('prompts')==original('baseline')['prompts']):
                if tag!='plainq4' or not name.endswith(('-0.json','-5.json')):
                    old.append(ref(name[7:-5]))
    immediate=controls('',19)
    old.extend(x for pair in immediate for x in pair)
    return dict(service=current,archive=run['archive'],artifact=artifact,comparison=comparison,
                original=plain,original_archive=control['archive'],prior_short_only=prior,
                matched_by='prompt array + choice index + token ids + text. Last choice reports cached_tokens=0.',
                warm_repeat_cached=warm,proofs=proofs,full_logits=False,qualification_granted=False,
                short=pairs_report(short,paced,old),short_paced='plainq4',
                short_immediate=summarize(immediate,[],immediate[0][0]),
                mixed=pairs_report(mixed,controls('long-',6)) if mixed else None)


if __name__=='__main__':
    out=review(*sys.argv[1:])
    (OUTPUT/(out['service']+'-outputs.json')).write_bytes(pack(out))
    for name in ('short','mixed'):
        z=out[name]
        if not z:
            continue
        print(name,[(z[k]['pairs_changed'],z[k]['pair_count']) for k in ('observed','control')],
              [a['restored']['outside'] for a in z['queries']],z['repeated_unseen_after_clean'])
