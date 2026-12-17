"""Compare the same seeded RPC sequence, without attributing a cause to matching words."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from tools.service_validation.sampling_plain import WAVES, REPEATS, check


def digest(data):
    return sha256(data).hexdigest()


def validate_row(doc, response, *, count, greedy):
    items=sorted(response['choices'],key=lambda x:x['index'])
    check(len(items)==count and [x['index'] for x in items]==list(range(count))
          and len(doc['prompts'])==count and doc['cached']==0
          and doc['sampling']==dict(seed=42,temperature=0 if greedy else 0.8,ignore_eos=True)
          and [x['text'] for x in items]==doc['text']
          and [x['token_ids'] for x in items]==doc['tokens'],'SEEDED_BODY')
    check(response['usage']['prompt_tokens_details']['cached_tokens']==0
          and response['usage']['completion_tokens']==count*4
          and response['usage']['prompt_tokens']==sum(len(x['prompt_token_ids']) for x in items)
          and all(x['finish_reason']=='length' and len(x['token_ids'])==4
                  and x['prompt_token_ids'] and len(x['logprobs']['token_logprobs'])==4
                  for x in items),'SEEDED_RESPONSE')
    for item in items:
        for lp in item['logprobs']['token_logprobs']:
            check(type(lp) in (int,float) and -9999 < lp <= 0, 'SEEDED_SCORE')
    return items


def inspect_window(folder, review, plain):
    stats=review['release']
    check(review['guard_ended'] and stats['exit']==0 and stats['removed']
          and stats['reason']==('plain' if plain else 'completed')
          and review['no_process_after']==[2,5] and review['device']['result']=='FINISHED'
          and not review['qualification_granted'],'SEEDED_RELEASE')
    if plain:
        check(not review['plain_preflight']['plugin'],'SEEDED_PLUGIN')
        paths={str(i):f'device/seeded-{i:02d}-' for i in range(REPEATS)}
    else:
        paths={}
        for row in review['validated']:
            check(row['row']==24 and row['primitive']=='repeat_counter' and row['audit']
                  and row['passed'] and row['recovered'] and row['recovery_result']=='state_verified'
                  and row['consumer']=='categorical_sample','SEEDED_ROLES')
            paths[row['mode']]='device/attempt-0/repeat_counter-'+row['mode']+'/'
        check(len(paths)==len(review['validated'])>0 and 'dcat' in paths,'SEEDED_ROUTES')
    needed={p+label+ext for p in paths.values() for label,_ in WAVES for ext in ('.raw','.json')}
    data={}
    with (folder/'evidence.tar.gz').open('rb') as f:
        check(digest_stream(f)==review['archive'],'SEEDED_ARCHIVE')
        f.seek(0)
        with tarfile.open(fileobj=f,mode='r|gz') as arc:
            for m in arc:
                if m.name in needed:
                    check(m.isfile() and m.name not in data,'SEEDED_FILE')
                    data[m.name]=arc.extractfile(m).read()
    check(set(data)==needed,'SEEDED_FILES')
    seen=set()
    result={}
    for route,prefix in paths.items():
        prior=0
        result[route]=records={}
        for label,size in WAVES:
            doc,raw=(data[prefix+label+ext] for ext in ('.json','.raw'))
            rec=json.loads(doc)
            response=json.loads(raw)
            check(response['id'] and response['id'] not in seen and prior<=rec['started']<rec['ended'],
                  'SEEDED_ORDER')
            prior=rec['ended']
            seen.add(response['id'])
            items=validate_row(rec,response,count=size,greedy=label=='greedy-control')
            records[label]=dict(prompts=[x['prompt_token_ids'] for x in items],
                                tokens=rec['tokens'],first_lps=[x['logprobs']['token_logprobs'][0] for x in items],
                                raw=digest(raw),record=digest(doc))
    return result


def digest_stream(f):
    h=sha256()
    for block in iter(lambda:f.read(1<<20),b''):
        h.update(block)
    return h.hexdigest()


def compare(root, output, plain, formal, measured):
    docs={}
    samples={}
    for tag in (plain,formal,measured):
        folder=Path(root)/('dcat-blue-1215-service-'+tag)
        docs[tag]=doc=json.loads((Path(output)/(tag+'-review.json')).read_bytes())
        samples[tag]=inspect_window(folder,doc,tag==plain)
    p=docs[plain]
    f=docs[formal]
    check(set(samples[formal])=={'cfe','dcat'} and set(samples[measured])=={'dcat'},
          'SEEDED_ENTRY')
    for tag in (formal,measured):
        doc=docs[tag]
        pref=doc['native_preflight']
        check(pref['plugin'] and pref['measure']==(tag==measured)
              and p['plain_preflight']['argv']+p['plain_preflight']['delta']==pref['launch']
              and p['model']==doc['model'] and p['device']['image']==doc['device']['image']
              and doc['build']['sha256']==p['build']['sha256'],'SEEDED_DEPLOYMENT')
    ids=samples[formal]['dcat']['base']['prompts']
    for batches in samples.values():
        for batch in batches.values():
            for label,n in WAVES:
                check(batch[label]['prompts']==ids[:n],'SEEDED_SAME_PREFIX')
    controls=list(samples[plain].values())
    matched=[]
    for tag in (formal,measured):
        for entry,call in samples[tag].items():
            off=call['restored']['tokens']
            diffs=[i for i,v in enumerate(off) if v!=call['base']['tokens'][i]]
            all_batches=[wave[label]['tokens'] for wave in controls
                         for label,count in WAVES if count==3 and label!='greedy-control']
            matched.append(dict(window=tag,entry=entry,diffs=diffs,
                                same_slot=[sum(v==wave['restored']['tokens'][i] for wave in controls)
                                           for i,v in enumerate(off)],
                                any_triplet=[sum(v==batch[i] for batch in all_batches) for i,v in enumerate(off)],
                                paired_denom=len(controls),triplet_denom=len(all_batches)))
    return dict(plain=plain,formal=formal,measured=measured,artifact=f['build']['sha256'],
                archives={k:v['archive'] for k,v in docs.items()},matched=matched,
                plain_first_tokens={k:dict(Counter(str(w[k]['tokens'][0][0]) for w in controls))
                                    for k,n in WAVES if n==3},
                samples=samples,qualification_granted=False,
                scope='Matched requests and token IDs, no claim of identical scheduling, kernel or random state.')
