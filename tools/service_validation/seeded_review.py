"""Compare the same seeded RPC sequence, without attributing a cause to matching words."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tarfile

if __package__:
    from .sampling_plain import WAVES, REPEATS, check
else:
    import importlib.util
    spec=importlib.util.spec_from_file_location('sampling_plain',Path(__file__).with_name('sampling_plain.py'))
    protocol=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    WAVES,REPEATS,check=protocol.WAVES,protocol.REPEATS,protocol.check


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


def first_score_gap(item):
    """Distance from the best returned logprob. No reverse mapping of decoded text to ID."""
    distribution=item['logprobs']['top_logprobs'][0]
    selected=item['logprobs']['token_logprobs'][0]
    check(distribution and all(type(p) in (float,int) and -9999<p<=0
                               for p in distribution.values()),'SEEDED_FIRST_DISTRIBUTION')
    check(type(selected) in (float,int) and -9999<selected<=0,'SEEDED_FIRST_SELECTION')
    # A text-keyed map can drop distinct tokens which decode identically.
    return max(selected,max(distribution.values()))-selected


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
                                first_gap_to_best_returned=[first_score_gap(x) for x in items],
                                raw=digest(raw),record=digest(doc))
    return result


def digest_stream(f):
    h=sha256()
    for block in iter(lambda:f.read(1<<20),b''):
        h.update(block)
    return h.hexdigest()


def control_support(restored, rows):
    """Compare joint responses as well as individual first draws at the same prefix."""
    choices=restored['tokens']
    check(rows and all(r['prompts']==restored['prompts'] and
          len(r['tokens'])==len(choices)==len(r['first_lps']) for r in rows),
          'SEEDED_SUPPORT_PROMPTS')
    support=[]
    for i,tokens in enumerate(choices):
        lp=[r['first_lps'][i] for r in rows if r['tokens'][i][0]==tokens[0]]
        support.append(dict(choice=i,first=tokens[0],first_count=len(lp),
                            first_lp=restored['first_lps'][i],
                            same_id_lp_range=[min(lp),max(lp)] if lp else None))
    return dict(count=len(rows),whole_matches=sum(choices==r['tokens'] for r in rows),
                by_choice=support)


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
            restored=call['restored']
            paired=control_support(restored,[w['restored'] for w in controls])
            all_random=control_support(restored,[w[k] for w in controls
                       for k,n in WAVES if n==3 and k!='greedy-control'])
            matched.append(dict(window=tag,entry=entry,diffs=diffs,
                                paired=paired,random_triplets=all_random,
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

def corroborate(contrast):
    """Require clean paths and empirical support for each previously unseen answer.

    A hit is a comparison of outcomes, never a causal attribution. Human review
    of the independent pressure and restoration evidence remains mandatory.
    """
    formal=contrast['formal']
    measured=contrast['measured']
    records={(m['window'],m['entry']):m for m in contrast['matched']}
    check(len(contrast['matched'])==3 and set(records)=={
        (formal,'dcat'),(formal,'cfe'),(measured,'dcat')},'SEEDED_ROUTE_SET')
    check(all(r['paired_denom']==REPEATS and r['triplet_denom']==REPEATS*5
              for r in records.values()),'SEEDED_SAMPLE_COUNT')
    check(not records[formal,'dcat']['diffs'] and not records[measured,'dcat']['diffs']
          and records[formal,'cfe']['diffs']==[0],'SEEDED_REPEAT_DRIFT')
    changed=records[formal,'cfe']
    check(changed['any_triplet'][0]>0,'SEEDED_UNSEEN_RESPONSE')
    return dict(paired=changed['same_slot'][0],paired_total=changed['paired_denom'],
                pooled=changed['any_triplet'][0],pooled_total=changed['triplet_denom'])
