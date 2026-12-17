"""Qwen4 post-clean variation. Preserve first disagreement and matched controls."""
from collections import Counter

from q4_compare19 import pack
from q4_preflight19 import check,read,sha
from paired_output21 import read_case,diff
from service_recovery20 import check_clean
from service_review20 import OUTPUT
from service_trial21 import MOE_WHEEL
from sequence_control22 import PHASES,WIDTHS


def answer(item,i):
    c=item['answers'][i]
    return (tuple(c['tokens']),c['text'])


def analyze(formal='qr21b', measured='qre21d', wheel=MOE_WHEEL):
    return compare_windows(formal, measured, wheel, persistent=False)


def compare_windows(formal, measured, wheel, *, persistent, vocabulary=False):
    if vocabulary:
        from service_trial21 import VOCAB_WHEEL
        check(wheel==VOCAB_WHEEL and persistent,'VOCAB_RECOVERY_CONTEXT')
    def load(file):
        return read(OUTPUT/file)
    comp=load(formal+'-outputs.json')
    logits=load(formal+'-logits.json')
    joint=load(formal+'-join.json')
    from service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_BUILDS, OUTPUT_WHEEL, RANGE_WHEEL
    if wheel==RANGE_WHEEL:
        from role_logits24 import report
        check(set(joint['variants'])=={'matmul.accumulation_range'} and report(formal)==logits
              and logits['range_proof']['finite_before_and_after'] and logits['range_proof']['rows']>0,
              'RANGE_INTERVAL')
    elif wheel in OUTPUT_BUILDS:
        # +Inf is the explicit target in this ON interval only. Re-derive the
        # signed positions, counts, and both finite OFF segments from raw bytes.
        from role_logits24 import report
        check(set(joint['variants'])=={'projection.nonfinite'} and report(formal)==logits
              and logits['output_proof']['finite_before_and_after'] and
              logits['output_proof']['rows']>0 and logits['nonfinite_tensors'],
              'OUTPUT_NONFINITE_INTERVAL')
    else:
        check(not logits['nonfinite_tensors'],'UNEXPECTED_NONFINITE')
    get,ref,plain,_,_,_=read_case('plainq4')
    check(comp['short_paced']=='plainq4' and plain['archive']==comp['prior_short_only']['plainq4']
          and logits['archive']==joint['measurement_archive']
          and joint['formal_archive']==comp['archive'] and comp['artifact']==joint['artifact']==wheel
          and joint['formal']==formal and joint['measured']==measured and formal!=measured,
          'MOE_CONTROL_SOURCE')
    control=[]
    for i in range(19):
        stem=f'sequence-{i:02d}-'
        control.append([ref(stem+str(k)) for k in (0,5)])
    check([diff(a,b) for a,b in control]==comp['short']['control']['changed_by_pair'],'CONTROL_PAIRS')
    epochs=[r for pair in control for r in pair]
    support=[Counter(answer(r,i) for r in epochs) for i in range(3)]
    counts=[[dict(tokens=list(a),text=t,n=n) for (a,t),n in v.items()] for v in support]
    cases=[]
    for tag in (formal,measured):
        read1,sample,raw,review,_,h=read_case(tag)
        check(raw['archive']==joint['formal_archive' if tag==formal else 'measurement_archive']
              and review['build']['sha256']==wheel and
              review['listener']['measure']==(tag==measured),'WINDOW')
        for row in review['validated']:
            root='attempt-0/'+row['primitive']+'-'+row['mode']+'/'
            check(row['passed'] and row['audit'] and row['recovery_result']=='state_verified'
                  and all(r['idle_audit'] for r in row['ranks']),'RESTORED')
            if vocabulary:
                check(row['row']==12 and row['primitive']=='vocabulary_int8','VOCAB_CONTROL_SCOPE')
            check_clean(read1(root+'close'),read1(root+'idle'),persistent,vocabulary=vocabulary)
            for i,(phase,width) in enumerate(zip(PHASES,WIDTHS,strict=True)):
                check(read1(root+phase)['prompts']==get('sequence-00-'+str(i))['prompts'] and
                      len(read1(root+phase)['prompts'])==width,'COHORT')
            a,b=[sample(root+k) for k in ('base','restored')]
            changed=diff(a,b)
            check(row['off_token_difference']==bool(changed),'DRIFT_CHECK')
            observations=[]
            for i in range(3):
                x,y=answer(a,i),answer(b,i)
                observations.append(dict(choice=i,before=x[1],after=y[1],
                        baseline_control_count=support[i][x],restored_control_count=support[i][y]))
            cases.append(dict(tag=tag,public=row['public'],mode=row['mode'],order=a['started'],
                         changed=changed,observations=observations,base=a['raw_sha256'],
                         restored=b['raw_sha256'],idle=h['device/'+root+'idle.json'],
                         close=h['device/'+root+'close.json']))
    return dict(cases=sorted(cases,key=lambda c:(c['tag'],c['order'])),
                comparison=comp['short']['observed'],control=comp['short']['control'],
                distribution=counts,control_archive=plain['archive'],formal=comp['archive'],
                measured=logits['archive'],full_logits_after_clean=logits['post_clean'],
                exact=not any(r['changed'] for r in cases),qualification_granted=False)


if __name__=='__main__':
    doc=analyze()
    print(doc['distribution'])
    print([(z['tag'],z['changed']) for z in doc['cases']])
    (OUTPUT/'qr21b-off-contrast.json').write_bytes(pack(doc))
