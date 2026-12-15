"""Compare dev1507 drift against independent no-extension output, never recast a failed exact comparison."""
from pathlib import Path
from paired_output21 import OUTPUT, audit, check, diff, pack, read, read_case, sha, values
from sequence_review22 import alternatives, distribution
from service_plain_review20 import compare
from service_trial21 import CONTRACT_WHEEL


def review(current, plain, paired, reference):
    data=audit(current,plain,paired,artifact=CONTRACT_WHEEL)
    ref,sample,manifest,_,d,h=read_case(reference)
    check(ref('sequence-end')['no_grant'] and ref('sequence-end')['plain'] and
          not manifest['plain_preflight']['plugin'] and ref('completed')['plain']
          and ref('release')['reason']=='plain','CONTROL_ACTIVE')
    check(manifest['archive']==read(OUTPUT/'sequence22.json')['without_extension']['archive'],
          'CONTROL_ARCHIVE')
    sequence=[sample(f'sequence-{i:02d}-{k}') for i in range(19) for k in range(6)]
    control=compare(reference,current)
    history=data['no_extension']
    same_protocol=[s for p in history['pairs'] for s in p]
    all_controls=data['original']+[history['baseline'],sample('warm-up'),sample('baseline')]+history['arrays']
    all_controls+=same_protocol+sequence
    after=[y for x,y in data['pairs']]
    before=[x for x,y in data['pairs']]
    # Prompt array and choice index stay part of the key even for warm-up.
    covered=values(all_controls)
    design=read(Path('.codex-tmp/dcat-blue-1215-service-'+reference)/'in/control-sequence.json')
    import json
    schedule_sha=sha(json.dumps(design,sort_keys=True).encode())
    check(schedule_sha==ref('sequence-end')['sequence_sha256']==json.loads(d['in/inputs.json'])['control-sequence.json'],
          'CONTROL_PROMPTS')
    data['other_control']=dict(window=reference,archive=manifest['archive'],control=control,
        raw_sha256=[s['raw_sha256'] for s in sequence],same_timing_claimed=False,
        schedule_sha256=schedule_sha)
    prompts=design['prompts']
    data['changes']=alternatives(data['pairs'],{'sequence':sequence,'paired':same_protocol},dict(prompts=prompts))
    data['match']=dict(before=distribution(before),after=distribution(after),
        warm_changes=diff(data['original'][0],data['pre_arm']),
        missing_warm=sorted(values([data['pre_arm']])-covered),
        missing_before=sorted(values(before)-covered),missing_after=sorted(values(after)-covered),
        continued_on_next_call=data['summary']['same_alternate_on_next_call'],
        exact_comparison_overridden=False)
    return data



if __name__=='__main__':
    import sys
    report=review(*sys.argv[1:])
    (OUTPUT/(report['window']+'-outputs.json')).write_bytes(pack(report))
    print(report['summary'])
    print({key:x for key,x in report['match'].items() if key not in ('before','after')})
